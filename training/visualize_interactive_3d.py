"""Interactive 3-D rollout viewer for Plan B PPO checkpoints.

The window shows a global 3-D trajectory with true-size UUV collision
capsules and a 1:1 local view around the closest-clearance pose.  Both
panels can be rotated by dragging with the mouse.

Example
-------
PYTHONPATH=. python -m training.visualize_interactive_3d --seed 500082
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = (
    ROOT / "output_model/ppo_curriculum_safe_v4_from_stage10/run.json"
)
DEFAULT_MODEL = (
    ROOT
    / "output_model/ppo_curriculum_safe_v4_from_stage10"
    / "best_stage_10_terrain_current_50kt.zip"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Interactive draggable 3-D rollout viewer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--seed", type=int, default=500082,
        help="environment seed for the deterministic episode",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL,
        help="PPO checkpoint path",
    )
    parser.add_argument(
        "--run", type=Path, default=DEFAULT_RUN,
        help="run.json used to reconstruct the Stage 10 environment",
    )
    parser.add_argument(
        "--stage", type=int, default=10,
        help="1-based curriculum stage used for playback",
    )
    parser.add_argument(
        "--device", default="auto",
        help="auto, cuda, cuda:0, or cpu",
    )
    parser.add_argument(
        "--elev", type=float, default=26.0,
        help="initial global 3-D camera elevation in degrees",
    )
    parser.add_argument(
        "--azim", type=float, default=-60.0,
        help="initial global 3-D camera azimuth in degrees",
    )
    parser.add_argument(
        "--local-window", type=float, default=42.0,
        help="half-width in metres of the true-scale local 3-D view",
    )
    parser.add_argument(
        "--save", type=Path, default=None,
        help="save a PNG instead of opening the interactive window",
    )
    parser.add_argument(
        "--dpi", type=int, default=160,
        help="DPI when --save is used",
    )
    return parser.parse_args()


def resolve_device(requested):
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if str(requested).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable; pass --device cpu or --device auto"
        )
    return str(requested)


def sample_height(grid, x_axis, y_axis, x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dx = float(x_axis[1] - x_axis[0])
    dy = float(y_axis[1] - y_axis[0])
    fx = np.clip((x - x_axis[0]) / dx, 0.0, len(x_axis) - 1.001)
    fy = np.clip((y - y_axis[0]) / dy, 0.0, len(y_axis) - 1.001)
    ix = np.floor(fx).astype(int)
    iy = np.floor(fy).astype(int)
    tx = fx - ix
    ty = fy - iy
    return (
        grid[iy, ix] * (1.0 - tx) * (1.0 - ty)
        + grid[iy, ix + 1] * tx * (1.0 - ty)
        + grid[iy + 1, ix] * (1.0 - tx) * ty
        + grid[iy + 1, ix + 1] * tx * ty
    )


def terrain_subset(terrain, x_axis, y_axis, xmin, xmax, ymin, ymax, stride):
    ix0 = max(0, int(np.searchsorted(x_axis, xmin)) - 1)
    ix1 = min(len(x_axis), int(np.searchsorted(x_axis, xmax)) + 2)
    iy0 = max(0, int(np.searchsorted(y_axis, ymin)) - 1)
    iy1 = min(len(y_axis), int(np.searchsorted(y_axis, ymax)) + 2)
    xs = x_axis[ix0:ix1:stride]
    ys = y_axis[iy0:iy1:stride]
    grid = terrain[iy0:iy1:stride, ix0:ix1:stride]
    return xs, ys, grid


def axis_vector(yaw, pitch):
    cp = math.cos(float(pitch))
    return np.array([
        cp * math.cos(float(yaw)),
        cp * math.sin(float(yaw)),
        -math.sin(float(pitch)),
    ], dtype=float)


def capsule_surface(center, yaw, pitch, radius, length, n_theta=32):
    center = np.asarray(center, dtype=float)
    forward = axis_vector(yaw, pitch)
    side = np.array(
        [-math.sin(float(yaw)), math.cos(float(yaw)), 0.0], dtype=float
    )
    up = np.cross(forward, side)
    up /= max(np.linalg.norm(up), 1e-9)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta)
    half = 0.5 * length
    alpha = np.linspace(0.0, 0.5 * math.pi, 8)
    s_left = -half - radius * np.sin(alpha)
    rho_left = radius * np.cos(alpha)
    s_mid = np.linspace(-half, half, 16)[1:-1]
    rho_mid = np.full_like(s_mid, radius)
    s_right = half + radius * np.sin(alpha)
    rho_right = radius * np.cos(alpha)
    axial = np.concatenate((s_left, s_mid, s_right))
    radial = np.concatenate((rho_left, rho_mid, rho_right))
    ss, tt = np.meshgrid(axial, theta, indexing="ij")
    rr = np.broadcast_to(radial[:, None], ss.shape)
    pts = (
        center[None, None, :]
        + ss[..., None] * forward[None, None, :]
        + rr[..., None] * (
            np.cos(tt)[..., None] * side[None, None, :]
            + np.sin(tt)[..., None] * up[None, None, :]
        )
    )
    return pts[..., 0], pts[..., 1], pts[..., 2]


def sphere_wire(center, radius, n_u=18, n_v=10):
    u = np.linspace(0.0, 2.0 * math.pi, n_u)
    v = np.linspace(0.0, math.pi, n_v)
    uu, vv = np.meshgrid(u, v)
    return (
        center[0] + radius * np.cos(uu) * np.sin(vv),
        center[1] + radius * np.sin(uu) * np.sin(vv),
        center[2] + radius * np.cos(vv),
    )


def draw_body(ax, state, radius, length, color, alpha, edge="none",
              linewidth=0.0, zorder=6):
    X, Y, Z = capsule_surface(
        state[:3], state[5], state[6], radius, length
    )
    kwargs = dict(
        color=color, alpha=alpha, antialiased=True, shade=True,
        zorder=zorder,
    )
    if edge != "none":
        kwargs.update(edgecolor=edge, linewidth=linewidth)
    ax.plot_surface(X, Y, Z, **kwargs)


def draw_body_guides(ax, state, radius, length, color="#7F1D1D", zorder=11):
    center = np.asarray(state[:3], dtype=float)
    forward = axis_vector(state[5], state[6])
    side = np.array(
        [-math.sin(float(state[5])), math.cos(float(state[5])), 0.0],
        dtype=float,
    )
    up = np.cross(forward, side)
    up /= max(np.linalg.norm(up), 1e-9)
    half = 0.5 * length
    ax.plot(
        [center[0] - forward[0] * half, center[0] + forward[0] * half],
        [center[1] - forward[1] * half, center[1] + forward[1] * half],
        [center[2] - forward[2] * half, center[2] + forward[2] * half],
        color=color, linewidth=1.4, zorder=zorder,
    )
    theta = np.linspace(0.0, 2.0 * math.pi, 42)
    for offset in (-half, 0.0, half):
        ring_center = center + offset * forward
        pts = (
            ring_center[None, :]
            + radius * (
                np.cos(theta)[:, None] * side[None, :]
                + np.sin(theta)[:, None] * up[None, :]
            )
        )
        ax.plot(
            pts[:, 0], pts[:, 1], pts[:, 2],
            color=color, linewidth=1.0, alpha=0.95, zorder=zorder,
        )


def set_equal_3d_limits(ax, xlim, ylim, zlim, exaggeration=1.0, zoom=1.0):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    spans = np.array([
        xlim[1] - xlim[0],
        ylim[1] - ylim[0],
        exaggeration * (zlim[1] - zlim[0]),
    ])
    ax.set_box_aspect(spans, zoom=zoom)


def rollout(args, device):
    from kinematic_uuv.env import KNOT_MPS
    from kinematic_uuv.gpu_batch_env import GpuTerrainVectorEnv
    from kinematic_uuv.policy import BoundedActorCriticPolicy
    from kinematic_uuv.ppo import ResidualPPO

    run = json.loads(args.run.read_text(encoding="utf-8"))
    stage = run["curriculum"][int(args.stage) - 1]
    kw = dict(run["env_kwargs"])
    kw.pop("max_steps", None)
    kw.update({
        "terrain_stage": stage["terrain_stage"],
        "goal_distance_range": tuple(stage["goal_distance_range"]),
        "pitch_control_enabled": stage["pitch_control_enabled"],
        "speed_control_enabled": stage["speed_control_enabled"],
        "current_speed_max": stage["current_speed_max"],
        "sonar_noise_std": stage["sonar_noise_std"],
        "nav_noise_scale": stage["nav_noise_scale"],
        "sonar_dropout": stage["sonar_dropout"],
        "reward_mode": stage["reward_mode"],
        "reached_bonus": stage["reached_bonus"],
        "timeout_penalty": stage["timeout_penalty"],
        "goal_depth_offset": float(stage.get("goal_depth_offset", 0.0)),
    })
    speed = float(stage["speed_knots"]) * KNOT_MPS
    horizon = int(stage["episode_steps"])
    env = GpuTerrainVectorEnv(
        1,
        horizon,
        (speed, speed),
        tensor_device=device,
        seed=int(args.seed),
        env_kwargs=kw,
    )
    model = ResidualPPO.load(
        str(args.model),
        device=device,
        custom_objects={"policy_class": BoundedActorCriticPolicy},
    )
    # Match the offline rollout/static-figure RNG convention: the constructor
    # consumes the first reset and this explicit reset produces the displayed
    # episode. Re-seeding here would sample a different terrain for the same
    # numeric seed.
    obs = env.reset()
    terrain = env.height_values[0].detach().cpu().numpy().copy()
    x_axis = env.x_axis.copy()
    y_axis = env.y_axis.copy()
    goal = env.goals[0].detach().cpu().numpy().copy()
    uuv_length = float(env.uuv_length)
    uuv_radius = float(env.uuv_radius)
    body_offsets = env.body_offsets.detach().cpu().numpy().copy()
    with torch.no_grad():
        _, init_clearance = env._body_swept_clearance(
            env.states[:, :3], env.states[:, 5], env.states[:, 6]
        )
    init_clearance = float(init_clearance[0].item())
    states = [env.states[0].detach().cpu().numpy().copy()]
    clearances = [init_clearance]
    currents = [env.currents[0].detach().cpu().numpy().copy()]
    actions = []
    outcome = None
    with torch.no_grad():
        for _step in range(horizon):
            action, _ = model.predict(obs, deterministic=True)
            current_before = env.currents[0].detach().cpu().numpy().copy()
            obs, _, dones, infos = env.step(action)
            info = infos[0]
            actions.append(np.asarray(action[0], dtype=float).copy())
            currents.append(current_before)
            if dones[0]:
                final_state = env.states[0].detach().cpu().numpy().copy()
                final_state[0:3] = [
                    info["position_x_m"],
                    info["position_y_m"],
                    info["position_z_m"],
                ]
                final_state[3] = info["speed_mps"]
                final_state[4] = info["yaw_rate_rad_s"]
                final_state[6] = info["pitch_rad"]
                dx = final_state[0] - states[-1][0]
                dy = final_state[1] - states[-1][1]
                final_state[5] = (
                    math.atan2(dy, dx)
                    if dx * dx + dy * dy > 1e-8
                    else states[-1][5]
                )
                final_state[7] = 0.0
                states.append(final_state)
                clearances.append(float(info["clearance_m"]))
                outcome = {
                    "success": bool(info["reached"]),
                    "collision": bool(info["collision"]),
                    "timeout": bool(info["timeout"]),
                    "out_of_bounds": bool(info["out_of_bounds"]),
                }
                break
            states.append(env.states[0].detach().cpu().numpy().copy())
            clearances.append(float(info["clearance_m"]))
    env.close()
    if outcome is None:
        outcome = {
            "success": False,
            "collision": False,
            "timeout": True,
            "out_of_bounds": False,
        }
    states = np.asarray(states, dtype=float)
    clearances = np.asarray(clearances, dtype=float)
    currents = np.asarray(currents, dtype=float)
    return {
        "seed": int(args.seed),
        "stage": stage,
        "terrain": terrain,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "goal": goal,
        "states": states,
        "clearances": clearances,
        "currents": currents,
        "actions": np.asarray(actions, dtype=float),
        "body_offsets": body_offsets,
        "uuv_length": uuv_length,
        "uuv_radius": uuv_radius,
        "outcome": outcome,
    }


def render_rollout(rollout, args, plt):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    states = rollout["states"]
    clearances = rollout["clearances"]
    terrain = rollout["terrain"]
    x_axis = rollout["x_axis"]
    y_axis = rollout["y_axis"]
    goal = rollout["goal"]
    currents = rollout["currents"]
    r = rollout["uuv_radius"]
    length = rollout["uuv_length"]
    pos = states[:, :3]
    n = len(pos) - 1
    ground = sample_height(
        terrain, x_axis, y_axis, pos[:, 0], pos[:, 1]
    )
    outcome = rollout["outcome"]
    if outcome["collision"]:
        outcome_text, outcome_color = "COLLISION", "#DC2626"
    elif outcome["success"]:
        outcome_text, outcome_color = "SUCCESS", "#16A34A"
    elif outcome["out_of_bounds"]:
        outcome_text, outcome_color = "OUT OF BOUNDS", "#D97706"
    else:
        outcome_text, outcome_color = "TIMEOUT", "#D97706"
    is_collision = bool(outcome["collision"])
    final_clearance = float(clearances[-1])
    min_index = int(np.nanargmin(clearances))
    min_clearance = float(clearances[min_index])

    fig = plt.figure(figsize=(18.0, 9.6), facecolor="white")
    grid = fig.add_gridspec(
        1, 2,
        left=0.035, right=0.975, top=0.88, bottom=0.095,
        width_ratios=[1.28, 1.0], wspace=0.08,
    )
    axg = fig.add_subplot(
        grid[0, 0], projection="3d", computed_zorder=False
    )
    axl = fig.add_subplot(
        grid[0, 1], projection="3d", computed_zorder=False
    )

    # ----- Global 3-D view -----
    xmin = min(float(pos[:, 0].min()), goal[0]) - 170.0
    xmax = max(float(pos[:, 0].max()), goal[0]) + 170.0
    ymin = min(float(pos[:, 1].min()), goal[1]) - 170.0
    ymax = max(float(pos[:, 1].max()), goal[1]) + 170.0
    xs, ys, zgrid = terrain_subset(
        terrain, x_axis, y_axis, xmin, xmax, ymin, ymax, stride=6
    )
    gx, gy = np.meshgrid(xs, ys)
    axg.plot_surface(
        gx, gy, zgrid, cmap="terrain", alpha=0.78, linewidth=0,
        antialiased=True, shade=True, zorder=1,
    )
    stem_step = max(1, n // 24)
    for k in range(0, n + 1, stem_step):
        axg.plot(
            [pos[k, 0], pos[k, 0]], [pos[k, 1], pos[k, 1]],
            [ground[k], pos[k, 2]], color="#475569",
            linewidth=0.55, alpha=0.38, zorder=2,
        )
    segments = np.stack((pos[:-1], pos[1:]), axis=1)
    path_collection = Line3DCollection(
        segments, cmap="RdYlGn", norm=Normalize(0.0, 30.0),
        linewidth=2.5, zorder=3,
    )
    path_collection.set_array(0.5 * (clearances[:-1] + clearances[1:]))
    axg.add_collection3d(path_collection)
    body_samples = np.unique(np.linspace(0, n, 11).round().astype(int))
    if min_index not in body_samples:
        body_samples = np.r_[body_samples, min_index]
    for k in body_samples:
        is_key = k == min_index
        draw_body(
            axg, states[k], r, length,
            color=("#DC2626" if is_collision and is_key else
                   "#EA580C" if is_key else "#F97316"),
            alpha=(0.78 if is_key else 0.46),
            edge=("#7F1D1D" if is_key else "none"),
            linewidth=(0.22 if is_key else 0.0),
            zorder=(9 if is_key else 6),
        )
    current_idx = np.unique(
        np.linspace(0, n, 12).round().astype(int)
    )[1:]
    for k in current_idx:
        vec = currents[k, :2] * 70.0
        axg.quiver(
            pos[k, 0], pos[k, 1], pos[k, 2],
            vec[0], vec[1], 0.0,
            color="#0284C7", linewidth=1.0, arrow_length_ratio=0.28,
            zorder=4,
        )
    gxw, gyw, gzw = sphere_wire(goal, 15.0)
    axg.plot_wireframe(
        gxw, gyw, gzw, color="#16A34A", linewidth=0.8,
        alpha=0.65, zorder=10,
    )
    axg.scatter(
        [pos[0, 0]], [pos[0, 1]], [pos[0, 2]],
        color="black", s=55, label="Start", depthshade=False, zorder=12,
    )
    axg.scatter(
        [goal[0]], [goal[1]], [goal[2]], color="#22C55E",
        marker="*", s=180, edgecolor="black",
        label="Goal sphere (r=15 m)", depthshade=False, zorder=12,
    )
    axg.scatter(
        [pos[-1, 0]], [pos[-1, 1]], [pos[-1, 2]],
        color=outcome_color,
        marker="X" if not outcome["success"] else "P",
        s=145, edgecolor="black", label=outcome_text,
        depthshade=False, zorder=13,
    )
    z_hi = max(float(np.nanmax(zgrid)), float(pos[:, 2].max())) + 35.0
    z_lo = max(
        0.0, min(float(np.nanmin(zgrid)), float(pos[:, 2].min())) - 15.0
    )
    set_equal_3d_limits(
        axg, (xmin, xmax), (ymin, ymax), (z_lo, z_hi),
        exaggeration=2.6, zoom=1.12,
    )
    axg.view_init(elev=float(args.elev), azim=float(args.azim))
    for axis in (axg.xaxis, axg.yaxis, axg.zaxis):
        axis.set_major_locator(MaxNLocator(5))
    axg.tick_params(labelsize=8.3)
    axg.set_xlabel("x (m)")
    axg.set_ylabel("y (m)")
    axg.set_zlabel("z (m, up)")
    axg.set_title(
        "Global 3-D trajectory + true-size UUV collision capsules\n"
        "(left-drag to rotate; z exaggerated 2.6x; current arrows = 70 m per m/s)",
        fontsize=11.0, pad=7,
    )
    axg.legend(
        loc="upper left", fontsize=8.0, framealpha=0.88,
        bbox_to_anchor=(0.0, 0.98),
    )
    colorbar = fig.colorbar(
        path_collection, ax=axg, orientation="horizontal",
        fraction=0.048, shrink=0.78, aspect=30, pad=0.025,
    )
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label(
        "UUV hull clearance (m; clamped at 30 m)", fontsize=8.8
    )

    # ----- Local true-scale 3-D view at closest clearance -----
    center = pos[min_index]
    window = float(args.local_window)
    lx0, lx1 = center[0] - window, center[0] + window
    ly0, ly1 = center[1] - window, center[1] + window
    lxs, lys, lz = terrain_subset(
        terrain, x_axis, y_axis, lx0, lx1, ly0, ly1, stride=1
    )
    lgx, lgy = np.meshgrid(lxs, lys)
    axl.plot_surface(
        lgx, lgy, lz, cmap="terrain", alpha=0.80, linewidth=0.14,
        edgecolor="#334155", antialiased=True, shade=True, zorder=1,
    )
    near = np.arange(
        max(0, min_index - 45), min(n, min_index + 35) + 1
    )
    axl.plot(
        pos[near, 0], pos[near, 1], pos[near, 2],
        color="#1D4ED8", linewidth=2.2, alpha=0.95, zorder=4,
    )
    for ghost in (min_index - 20, min_index - 10):
        if ghost >= 0:
            draw_body(
                axl, states[ghost], r, length,
                color="#64748B", alpha=0.16, zorder=3,
            )
    draw_body(
        axl, states[min_index], r, length,
        color="#DC2626" if is_collision else "#EA580C",
        alpha=0.78, edge="#7F1D1D", linewidth=0.22, zorder=10,
    )
    draw_body_guides(axl, states[min_index], r, length, zorder=11)
    forward = axis_vector(states[min_index, 5], states[min_index, 6])
    centers = (
        states[min_index, :3][None, :]
        + rollout["body_offsets"][:, None] * forward[None, :]
    )
    ground_pts = sample_height(
        terrain, x_axis, y_axis, centers[:, 0], centers[:, 1]
    )
    point_clearance = centers[:, 2] - ground_pts - r
    worst = int(np.argmin(point_clearance))
    contact_center = centers[worst]
    contact_ground = float(ground_pts[worst])
    sx, sy, sz = sphere_wire(contact_center, r)
    axl.plot_wireframe(
        sx, sy, sz, color="#991B1B", linewidth=1.0,
        alpha=0.95, zorder=13,
    )
    axl.plot(
        [contact_center[0], contact_center[0]],
        [contact_center[1], contact_center[1]],
        [contact_ground, contact_center[2]],
        color="#991B1B", linewidth=1.8, zorder=12,
    )
    axl.scatter(
        [contact_center[0]], [contact_center[1]], [contact_ground],
        color="#991B1B", s=42, depthshade=False, zorder=14,
    )
    axl.scatter(
        centers[:, 0], centers[:, 1], centers[:, 2],
        color="black", s=2.4, alpha=0.42, depthshade=False, zorder=12,
    )
    axl.set_xlim(lx0, lx1)
    axl.set_ylim(ly0, ly1)
    zmin = min(float(lz.min()), contact_ground) - 3.0
    zmax = max(float(lz.max()), float(center[2]) + 8.0)
    set_equal_3d_limits(
        axl, (lx0, lx1), (ly0, ly1), (zmin, zmax),
        exaggeration=1.0, zoom=1.14,
    )
    yaw_deg = math.degrees(float(states[min_index, 5]))
    axl.view_init(elev=21.0, azim=yaw_deg - 90.0)
    for axis in (axl.xaxis, axl.yaxis, axl.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    axl.tick_params(labelsize=8.3)
    axl.set_xlabel("x (m)")
    axl.set_ylabel("y (m)")
    axl.set_zlabel("z (m, up)")
    axl.set_title(
        "Closest-clearance pose — true 1:1 scale\n"
        f"71-sphere capsule r={r:.2f} m, center span {length:.2f} m | "
        f"clearance={min_clearance:.2f} m (t={min_index * 0.1:.1f} s)\n"
        "Orange/red capsule + wireframe worst sphere + current path; drag to rotate",
        fontsize=10.2, pad=6,
    )

    fig.suptitle(
        f"Plan B / Stage {int(args.stage)} — Safe-v4 best checkpoint — seed {args.seed} — {outcome_text}\n"
        f"{n} steps ({n * 0.1:.1f} s) | final goal distance {np.linalg.norm(goal - pos[-1]):.2f} m "
        f"| minimum hull clearance {min_clearance:.2f} m",
        fontsize=14.5, y=0.972, color="#0F172A",
    )
    fig.text(
        0.5, 0.022,
        "Interactive controls: left-drag on either 3-D panel to rotate | "
        "right-drag to pan | toolbar pan/zoom/save | close window to exit",
        ha="center", va="bottom", fontsize=9.4, color="#334155",
    )
    return fig


def main():
    args = parse_args()
    import matplotlib
    if args.save is not None:
        matplotlib.use("Agg")
    else:
        try:
            import tkinter  # noqa: F401
            matplotlib.use("TkAgg")
        except Exception:
            pass
    import matplotlib.pyplot as plt

    device = resolve_device(args.device)
    print(
        f"Replaying seed {args.seed} with {args.model} on {device}...",
        flush=True,
    )
    data = rollout(args, device)
    outcome = data["outcome"]
    print(
        f"Outcome: {outcome} | steps={len(data['states']) - 1} | "
        f"min_clearance={np.nanmin(data['clearances']):.2f} m",
        flush=True,
    )
    fig = render_rollout(data, args, plt)
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=args.dpi)
        print(f"Saved {args.save}", flush=True)
        plt.close(fig)
        return
    plt.show()


if __name__ == "__main__":
    main()
