"""Decoupled MPC teacher: lateral (x,y,psi) + vertical (z,pitch) + speed.

No external QP library is required; each short-horizon linear MPC is solved
with a bounded L-BFGS-B problem over the action sequence.  The global path
comes from the Hybrid A* teacher path; speed/terminal logic is reused from
the existing teacher helper.
"""
import math

import numpy as np
from scipy.optimize import minimize

from .teacher import teacher_action


class DecoupledMPCTeacher:
    def __init__(self, horizon=8, lateral_pos_weight=1.0,
                 lateral_heading_weight=25.0, vertical_z_weight=1.0,
                 vertical_pitch_weight=5.0, control_weight=0.05,
                 rate_weight=0.02):
        self.horizon = int(horizon)
        self.w_pos = float(lateral_pos_weight)
        self.w_heading = float(lateral_heading_weight)
        self.w_z = float(vertical_z_weight)
        self.w_pitch = float(vertical_pitch_weight)
        self.w_u = float(control_weight)
        self.w_rate = float(rate_weight)
        self._warm_lateral = None
        self._warm_vertical = None
        self.last_solver_status = {}
        self.last_prediction_error = None
        self._pending_prediction = None

    @staticmethod
    def _filter_alpha(env, dt):
        tau = max(0.0, float(getattr(env, "actuator_tau", 0.0)))
        return 1.0 if tau <= 0.0 else min(1.0, dt / tau)

    @staticmethod
    def _pitch_dynamics_step(pitch, rate, filtered_action, command, alpha,
                             max_rate, accel_limit, dt, max_pitch):
        filtered_action += alpha * (float(np.clip(command, -1.0, 1.0))
                                    - filtered_action)
        target_rate = filtered_action * max_rate
        rate_new = float(np.clip(
            target_rate, rate - accel_limit * dt, rate + accel_limit * dt
        ))
        unclipped_pitch = pitch + rate_new * dt
        pitch_new = float(np.clip(unclipped_pitch, -max_pitch, max_pitch))
        # Match env.step(): at a pitch stop, discard rate that pushes farther
        # into the stop so the controller can predict reversal correctly.
        if abs(pitch_new) >= max_pitch and np.sign(rate_new) == np.sign(pitch_new):
            rate_new = 0.0
        return filtered_action, pitch_new, rate_new

    @staticmethod
    def _warm_start(previous, horizon):
        if previous is None or len(previous) != horizon:
            return np.zeros(horizon, dtype=float)
        return np.concatenate((previous[1:], previous[-1:])).astype(float)

    def _minimize(self, key, cost):
        previous = getattr(self, f"_warm_{key}")
        bounds = [(-1.0, 1.0)] * self.horizon
        options = {"maxiter": 30, "ftol": 1e-9, "gtol": 1e-8,
                   "eps": 1e-3}
        initial = self._warm_start(previous, self.horizon)
        result = minimize(
            cost, initial, method="L-BFGS-B", bounds=bounds, options=options,
        )
        restarts = 0
        # Nonlinear actuator/pitch saturation can create a flat local basin
        # around the warm start. Probe saturated control sequences and restart
        # only when one is measurably better; this avoids accepting a zero
        # gradient iterate while the tracking error is still large.
        valid_result = (np.asarray(result.x).shape == (self.horizon,)
                        and np.all(np.isfinite(result.x))
                        and np.isfinite(result.fun))
        if valid_result:
            alternatives = [np.ones(self.horizon), -np.ones(self.horizon)]
            seed = min(alternatives, key=cost)
            seed_cost = float(cost(seed))
            if seed_cost < float(result.fun) - max(1e-6, abs(float(result.fun)) * 1e-4):
                restarted = minimize(
                    cost, seed, method="L-BFGS-B", bounds=bounds,
                    options=options,
                )
                restarts = 1
                restarted_valid = (
                    np.asarray(restarted.x).shape == (self.horizon,)
                    and np.all(np.isfinite(restarted.x))
                    and np.isfinite(restarted.fun)
                )
                if restarted_valid and restarted.fun < result.fun:
                    result = restarted
        valid = (np.asarray(result.x).shape == (self.horizon,)
                 and np.all(np.isfinite(result.x)) and np.isfinite(result.fun))
        self.last_solver_status[key] = {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "iterations": int(getattr(result, "nit", 0)),
            "restarts": restarts,
            "objective": float(result.fun) if np.isfinite(result.fun) else None,
        }
        if not valid:
            fallback = self._warm_start(previous, self.horizon)
            return float(fallback[0])
        solution = np.clip(np.asarray(result.x, dtype=float), -1.0, 1.0)
        setattr(self, f"_warm_{key}", solution.copy())
        return float(solution[0])

    @staticmethod
    def _reference(path, position, speed, dt, horizon, current,
                   start_index=None, return_index=False):
        """Build time references from a projected path point.

        Once initialized, nearest-point search is local and may move back only
        a couple of segments. This avoids jumping to a geometrically nearby
        but topologically unrelated branch of a folded path.
        """
        path = np.asarray(path, dtype=float)
        if len(path) < 2:
            return (None, None) if return_index else None
        xy = path[:, :2]
        segments = np.diff(xy, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        arc = np.concatenate([[0.0], np.cumsum(lengths)])
        if start_index is None:
            lo, hi = 0, len(segments)
        else:
            lo = max(0, int(start_index) - 2)
            hi = min(len(segments), int(start_index) + 14)
        best = None
        for j in range(lo, hi):
            denom = float(np.dot(segments[j], segments[j]))
            if denom <= 1e-12:
                continue
            fraction = float(np.clip(
                np.dot(np.asarray(position[:2]) - xy[j], segments[j]) / denom,
                0.0, 1.0,
            ))
            projected = xy[j] + fraction * segments[j]
            error = float(np.sum((projected - position[:2]) ** 2))
            if best is None or error < best[0]:
                best = (error, j, fraction)
        if best is None:
            return (None, None) if return_index else None
        _, idx, fraction = best
        s0 = float(arc[idx] + fraction * lengths[idx])
        refs = []
        for k in range(1, horizon + 1):
            s = min(s0 + max(speed, 1.0) * dt * k, float(arc[-1]))
            j = int(np.searchsorted(arc, s, side="right") - 1)
            j = min(max(j, 0), len(path) - 2)
            denom = max(float(arc[j + 1] - arc[j]), 1e-9)
            alpha = float(np.clip((s - arc[j]) / denom, 0.0, 1.0))
            p = path[j] + alpha * (path[j + 1] - path[j])
            tangent = path[j + 1, :2] - path[j, :2]
            horizontal = max(float(np.linalg.norm(tangent)), 1e-9)
            yaw = math.atan2(tangent[1], tangent[0])
            pitch = math.atan2(
                -(path[j + 1, 2] - path[j, 2]), horizontal
            )
            refs.append((p[0], p[1], p[2], yaw, pitch))
        return (refs, idx) if return_index else refs

    @staticmethod
    def _wrap(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def _solve_lateral(self, env, refs, speed, dt):
        x0, y0 = float(env.state["position"][0]), float(env.state["position"][1])
        yaw0 = float(env.state["yaw"])
        rate0 = float(env.state["yaw_rate"])
        yaw_limit = float(env._yaw_rate_limit())
        accel_limit = float(env.max_yaw_accel)
        cur0 = np.asarray(env.current, dtype=float).copy()
        alpha = self._filter_alpha(env, dt)
        filtered0 = float(np.asarray(getattr(env, "filtered_action", np.zeros(3)))[1])
        def cost(u):
            x, y, yaw, rate = x0, y0, yaw0, rate0
            filtered = filtered0
            cur = cur0.copy()
            total = 0.0
            for k in range(self.horizon):
                filtered += alpha * (float(np.clip(u[k], -1.0, 1.0)) - filtered)
                target = filtered * yaw_limit
                rate_new = float(np.clip(
                    target, rate - accel_limit * dt, rate + accel_limit * dt
                ))
                yaw_new = self._wrap(yaw + rate_new * dt)
                cur[:2] *= max(0.0, 1.0 - dt / max(
                    float(getattr(env, "current_tau", 20.0)), 0.1
                ))
                x_new = x + (speed * math.cos(yaw_new) + cur[0]) * dt
                y_new = y + (speed * math.sin(yaw_new) + cur[1]) * dt
                xr, yr, _, yaw_ref = refs[k][:4]
                ex = x_new - xr; ey = y_new - yr
                eh = self._wrap(yaw_new - yaw_ref)
                total += (
                    self.w_pos * (ex * ex + ey * ey)
                    + self.w_heading * eh * eh
                    + self.w_rate * rate_new * rate_new
                    + self.w_u * float(u[k]) * float(u[k])
                )
                x, y, yaw, rate = x_new, y_new, yaw_new, rate_new
            return total
        return self._minimize("lateral", cost)

    def _solve_vertical(self, env, refs, speed, dt):
        z0 = float(env.state["position"][2])
        pitch0 = float(env.state["pitch"])
        rate0 = float(env.state["pitch_rate"])
        max_pitch = float(env.max_pitch)
        max_rate = float(env.max_pitch_rate)
        accel_limit = float(env.max_yaw_accel)
        cur_z0 = float(env.current[2])
        alpha = self._filter_alpha(env, dt)
        filtered0 = float(np.asarray(getattr(env, "filtered_action", np.zeros(3)))[2])
        def cost(u):
            z, pitch, rate = z0, pitch0, rate0
            filtered = filtered0
            cur_z = cur_z0
            total = 0.0
            for k in range(self.horizon):
                filtered, pitch_new, rate_new = self._pitch_dynamics_step(
                    pitch, rate, filtered, u[k], alpha, max_rate,
                    accel_limit, dt, max_pitch,
                )
                cur_z *= max(0.0, 1.0 - dt / max(
                    float(getattr(env, "current_tau", 20.0)), 0.1
                ))
                z_new = z - speed * math.sin(pitch_new) * dt + cur_z * dt
                z_ref = refs[k][2]
                ez = z_new - z_ref
                total += (
                    self.w_z * ez * ez
                    + self.w_pitch * (pitch_new - refs[k][4]) ** 2
                    + self.w_rate * rate_new * rate_new
                    + self.w_u * float(u[k]) * float(u[k])
                )
                z, pitch, rate = z_new, pitch_new, rate_new
            return total
        return self._minimize("vertical", cost)

    def action(self, env):
        # A reused environment can be reset between episodes. Do not compare
        # against the previous episode or seed its first solve with stale input.
        if int(getattr(env, "steps", -1)) == 0:
            self._warm_lateral = None
            self._warm_vertical = None
            self._pending_prediction = None
            self._path_index = None
            self.last_prediction_error = None
            self.last_solver_status = {}
        if self._pending_prediction is not None:
            predicted = self._pending_prediction
            self.last_prediction_error = {
                "position": (np.asarray(env.state["position"], dtype=float)
                             - predicted["position"]).copy(),
                "yaw_rate": float(env.state["yaw_rate"] - predicted["yaw_rate"]),
                "pitch_rate": float(env.state["pitch_rate"] - predicted["pitch_rate"]),
            }
        observation = env.teacher_observation()
        path = env._current_path()
        base = teacher_action(
            observation,
            env.teacher_path_observation(),
            sonar_range_max=env.sonar_range_max,
        )
        dt = float(env.dt)
        speed = float(env.state["speed"])
        use_monotonic_progress = (
            getattr(env, "planner_mode", "hybrid") == "hybrid"
        )
        start_index = self._path_index if use_monotonic_progress else None
        refs, path_index = self._reference(
            path, env.state["position"], speed, dt, self.horizon,
            env.current, start_index, return_index=True,
        )
        self._path_index = path_index if use_monotonic_progress else None
        if refs is None:
            return base
        yaw_action = self._solve_lateral(env, refs, speed, dt)
        pitch_action = self._solve_vertical(env, refs, speed, dt)
        filtered = np.asarray(getattr(env, "filtered_action", np.zeros(3)), dtype=float).copy()
        alpha = self._filter_alpha(env, dt)
        filtered[1] += alpha * (yaw_action - filtered[1])
        yaw_rate = float(np.clip(
            filtered[1] * env._yaw_rate_limit(),
            env.state["yaw_rate"] - env.max_yaw_accel * dt,
            env.state["yaw_rate"] + env.max_yaw_accel * dt,
        ))
        filtered[2], pitch, pitch_rate = self._pitch_dynamics_step(
            float(env.state["pitch"]), float(env.state["pitch_rate"]),
            float(filtered[2]), pitch_action, alpha,
            float(env.max_pitch_rate), float(env.max_yaw_accel), dt,
            float(env.max_pitch),
        )
        yaw = self._wrap(float(env.state["yaw"]) + yaw_rate * dt)
        current = np.asarray(env.current, dtype=float).copy()
        current *= max(0.0, 1.0 - dt / max(float(env.current_tau), 0.1))
        position = np.asarray(env.state["position"], dtype=float).copy()
        position += np.array([
            speed * math.cos(pitch) * math.cos(yaw),
            speed * math.cos(pitch) * math.sin(yaw),
            -speed * math.sin(pitch),
        ]) * dt + current * dt
        self._pending_prediction = {
            "position": position, "yaw_rate": yaw_rate,
            "pitch_rate": pitch_rate,
        }
        return np.array([
            float(base[0]), float(yaw_action), float(pitch_action)
        ], dtype=np.float32)


def decoupled_mpc_action(env):
    controller = getattr(env, "_mpc_teacher", None)
    if controller is None:
        controller = DecoupledMPCTeacher()
        env._mpc_teacher = controller
    return controller.action(env)
