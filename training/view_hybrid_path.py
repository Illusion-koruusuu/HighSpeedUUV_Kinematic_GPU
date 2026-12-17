"""Interactive Hybrid A* path + UUV collision-volume viewer.

Examples
--------
python -m training.view_hybrid_path --seed 7123 --backend TkAgg
python -m training.view_hybrid_path --seed 7123 --backend WebAgg
"""
import argparse
from pathlib import Path

import numpy as np


def _capsule(center, tangent3, length, radius, nu=18, nv=12):
    t = tangent3 / np.linalg.norm(tangent3)
    a = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(t, a)) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    u = np.cross(t, a); u /= np.linalg.norm(u)
    v = np.cross(t, u)
    uu = np.linspace(0, 2 * np.pi, nu)
    vv = np.linspace(0, np.pi, nv)
    U, V = np.meshgrid(uu, vv)
    X = (length / 2.0) * np.cos(V)
    Y = radius * np.sin(V) * np.cos(U)
    Z = radius * np.sin(V) * np.sin(U)
    pts = (center[None, None, :]
           + X[..., None] * t[None, None, :]
           + Y[..., None] * u[None, None, :]
           + Z[..., None] * v[None, None, :])
    return pts[..., 0], pts[..., 1], pts[..., 2]


def _compute(seed):
    from kinematic_uuv.env import KinematicUUVEnv
    from kinematic_uuv.hybrid_planner import (
        build_esdf, UUVBody, HybridAStar, smooth_and_validate,
    )
    env = KinematicUUVEnv(
        max_steps=1500, terrain_stage=3, terrain_follow_height=90.0,
        use_dijkstra=True, use_privileged=False,
    )
    env.reset(seed=seed)
    terrain = env.terrain
    start = env.state["position"][:2].copy()
    goal = env.goal[:2].copy()
    old = env._current_path().copy()
    esdf = build_esdf(terrain, resolution=10.0)
    body = UUVBody(env.uuv_length, env.uuv_radius, spheres=7)
    planner = HybridAStar(
        terrain, esdf, body, follow_height=90.0, resolution=20.0,
        heading_bins=36, step=40.0, turn_radius=30.0,
        goal_tolerance=30.0, clearance_margin=3.0,
        max_expansions=20000,
    )
    res = planner.plan(start, goal)
    sm = smooth_and_validate(
        res, terrain, esdf, body, clearance_margin=2.0, samples=250
    )
    path = sm.path if sm.success else res.path
    yaw = sm.yaw if sm.success else res.yaw
    clearance = sm.clearance if sm.success else res.clearance
    env.close()
    return dict(
        terrain_height=terrain.height_grid,
        terrain_x=terrain.x_axis,
        terrain_y=terrain.y_axis,
        path=path, old=old, yaw=yaw, clearance=clearance,
        start=start, goal=goal,
        uuv_length=float(body.length), uuv_radius=float(body.radius),
        seed=seed,
    )


def _load_or_compute(args):
    if args.input is not None:
        with np.load(args.input) as archive:
            return {key: archive[key] for key in archive.files}
    cache = Path(
        f"docs/figures/uuv_hybrid_planner_20261214/hybrid_path_seed{args.seed}.npz"
    )
    if cache.is_file() and not args.recompute:
        with np.load(cache) as archive:
            return {key: archive[key] for key in archive.files}
    data = _compute(args.seed)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        terrain_height=data["terrain_height"],
        terrain_x=data["terrain_x"],
        terrain_y=data["terrain_y"],
        path=data["path"],
        old=data["old"],
        yaw=data["yaw"],
        clearance=data["clearance"],
        start=data["start"],
        goal=data["goal"],
        uuv_length=data["uuv_length"],
        uuv_radius=data["uuv_radius"],
        seed=np.array([args.seed]),
    )
    print(f"Saved cache {cache}", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7123)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--backend", default="TkAgg")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use(args.backend, force=True)
    import matplotlib.pyplot as plt

    data = _load_or_compute(args)
    terrain_height = np.asarray(data["terrain_height"])
    terrain_x = np.asarray(data["terrain_x"])
    terrain_y = np.asarray(data["terrain_y"])
    path = np.asarray(data["path"])
    old = np.asarray(data["old"])
    start = np.asarray(data["start"])
    goal = np.asarray(data["goal"])
    length = float(data["uuv_length"])
    radius = float(data["uuv_radius"])
    SURFACE = 300.0
    depth_grid = SURFACE - terrain_height
    path = path.copy()
    old = old.copy()
    # The saved path/old use the environment z-up convention; convert to NED
    # depth: z_NED = 300 - z_up.
    path[:, 2] = SURFACE - path[:, 2]
    old[:, 2] = SURFACE - old[:, 2]
    from kinematic_uuv.terrain import SeabedTerrain
    terrain = SeabedTerrain(terrain_height, terrain_x, terrain_y)
    start_depth = SURFACE - (float(terrain.height(start[0], start[1])) + 90.0)
    goal_depth = SURFACE - (float(terrain.height(goal[0], goal[1])) + 90.0)
    gx, gy = np.meshgrid(terrain_x, terrain_y)

    fig = plt.figure(figsize=(17, 12), constrained_layout=True)
    ax = fig.add_subplot(2, 1, 1, projection="3d")
    ax.plot_surface(
        gx, gy, depth_grid, cmap="terrain", alpha=0.65,
        linewidth=0, antialiased=False, rcount=280, ccount=280,
    )
    ax.plot(old[:, 0], old[:, 1], old[:, 2], color="#94A3B8",
            ls="--", lw=1.5, label="old 3D Dijkstra")
    ax.plot(path[:, 0], path[:, 1], path[:, 2], color="#7C3AED",
            lw=3.0, zorder=10, label="Hybrid A* + ESDF")
    for frac in np.linspace(0.08, 0.92, 10):
        i = int(frac * (len(path) - 1))
        tangent = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        X, Y, Z = _capsule(path[i], tangent, length, radius)
        ax.plot_surface(X, Y, Z, color="#EF4444", alpha=0.42, linewidth=0)
    ax.scatter(start[0], start[1], start_depth, marker="*",
               s=220, c="black", zorder=20, label="start")
    ax.scatter(goal[0], goal[1], goal_depth, marker="X",
               s=200, c="#16A34A", zorder=20, label="goal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_zlabel("z_NED (m, depth)")
    ax.set_box_aspect([4500.0, 5000.0, 300.0 * 2.5])
    ax.view_init(elev=24, azim=-58)
    ax.computed_zorder = False
    ax.invert_zaxis()
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(
        "Hybrid A* + 3D ESDF + multi-sphere UUV | "
        "left-drag rotate, right-drag zoom, middle-drag pan"
    )

    ax2 = fig.add_subplot(2, 1, 2)
    cf = ax2.contourf(terrain_x, terrain_y, depth_grid, levels=30, cmap="terrain")
    ax2.plot(old[:, 0], old[:, 1], color="#94A3B8", ls="--", lw=1.2,
             label="old Dijkstra")
    ax2.plot(path[:, 0], path[:, 1], color="#7C3AED", lw=2.5,
             label="Hybrid A*")
    for frac in np.linspace(0.08, 0.92, 10):
        i = int(frac * (len(path) - 1))
        tangent = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        tangent = tangent[:2] / max(np.linalg.norm(tangent[:2]), 1e-9)
        normal = np.array([-tangent[1], tangent[0]])
        th = np.linspace(0, 2 * np.pi, 40)
        ex = path[i, 0] + (length / 2) * np.cos(th) * tangent[0] + radius * np.sin(th) * normal[0]
        ey = path[i, 1] + (length / 2) * np.cos(th) * tangent[1] + radius * np.sin(th) * normal[1]
        ax2.plot(ex, ey, color="#EF4444", lw=1.2, alpha=0.8)
    ax2.scatter(start[0], start[1], marker="*", s=150, c="black",
                zorder=10, label="start")
    ax2.scatter(goal[0], goal[1], marker="X", s=140, c="#16A34A",
                zorder=10, label="goal")
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (m)"); ax2.set_ylabel("y (m)")
    ax2.set_title("Top view: scroll to zoom, toolbar pan")
    ax2.legend(loc="upper right", fontsize=8)
    fig.colorbar(cf, ax=ax2, shrink=0.8, label="z_NED (m)")
    fig.suptitle(
        f"Random map seed={args.seed} | Hybrid A* | "
        f"UUV L={length:.2f} m, D={2*radius:.2f} m",
        fontsize=13,
    )
    if args.backend.lower() == "webagg":
        print("Open the WebAgg URL shown by Matplotlib in your browser.", flush=True)
    plt.show()


if __name__ == "__main__":
    main()
