#Grey Wolf Optimiser
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# PCB routing grid (0 = free routing space, 1 = IC/keep-out block)
rows, cols = 40, 50
pcb_grid = np.zeros((rows, cols), dtype=int)

# Board boundary keep-out margin
pcb_grid[0:2, :] = 1
pcb_grid[-2:, :] = 1
pcb_grid[:, 0:2] = 1
pcb_grid[:, -2:] = 1

# Component keep-out blocks
ic_blocks = [
    (8, 17, 10, 18),
    (8, 16, 25, 34),
    (22, 31, 12, 20),
    (20, 29, 27, 36),
]
for r1, r2, c1, c2 in ic_blocks:
    pcb_grid[r1:r2, c1:c2] = 1

pad_start = (4.0, 5.0)     # (y, x) source pin
pad_goal = (35.0, 44.0)    # (y, x) target pin


def trace_obstacle_penalty(p1, p2, grid, samples=30):
    ys = np.linspace(p1[0], p2[0], samples)
    xs = np.linspace(p1[1], p2[1], samples)
    rr = np.clip(np.rint(ys).astype(int), 0, grid.shape[0] - 1)
    cc = np.clip(np.rint(xs).astype(int), 0, grid.shape[1] - 1)
    return float(np.sum(grid[rr, cc] == 1))


def bend_penalty(route):
    if len(route) < 3:
        return 0.0
    v1 = np.diff(route[:-1], axis=0)
    v2 = np.diff(route[1:], axis=0)
    n1 = np.linalg.norm(v1, axis=1) + 1e-8
    n2 = np.linalg.norm(v2, axis=1) + 1e-8
    cos_theta = np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -1.0, 1.0)
    angles = np.arccos(cos_theta)
    return float(np.sum(angles ** 2))


def pcb_trace_cost(waypoints_flat, start_pt, goal_pt, grid, num_waypoints):
    pts = waypoints_flat.reshape(num_waypoints, 2)
    route = np.vstack([start_pt, pts, goal_pt])

    seg_lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)
    wire_length = float(np.sum(seg_lengths))

    hits = 0.0
    for i in range(len(route) - 1):
        hits += trace_obstacle_penalty(route[i], route[i + 1], grid)

    w_collision = 40.0
    w_bend = 1.5
    return wire_length + w_collision * hits + w_bend * bend_penalty(route)


def gwo_pcb_routing(
    grid,
    start_pt,
    goal_pt,
    num_waypoints=8,
    n_wolves=35,
    max_iter=180,
):
    dim = num_waypoints * 2
    lower = np.tile([2.0, 2.0], num_waypoints)
    upper = np.tile([grid.shape[0] - 3.0, grid.shape[1] - 3.0], num_waypoints)

    t = np.linspace(0.12, 0.88, num_waypoints)[:, None]
    base_line = (1 - t) * np.array(start_pt) + t * np.array(goal_pt)
    wolves = np.zeros((n_wolves, dim))
    for i in range(n_wolves):
        init_pts = base_line + np.random.normal(0, 5.0, size=(num_waypoints, 2))
        wolves[i] = np.clip(init_pts.ravel(), lower, upper)

    fitness = np.array([
        pcb_trace_cost(w, start_pt, goal_pt, grid, num_waypoints) for w in wolves
    ])

    sorted_idx = np.argsort(fitness)
    alpha_pos = wolves[sorted_idx[0]].copy()
    alpha_score = float(fitness[sorted_idx[0]])
    beta_pos = wolves[sorted_idx[1]].copy()
    beta_score = float(fitness[sorted_idx[1]])
    delta_pos = wolves[sorted_idx[2]].copy()
    delta_score = float(fitness[sorted_idx[2]])

    history = [alpha_score]

    for it in range(max_iter):
        a = 2.0 * (1.0 - it / max_iter)

        for i in range(n_wolves):
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A1 = 2.0 * a * r1 - a
            C1 = 2.0 * r2
            D_alpha = np.abs(C1 * alpha_pos - wolves[i])
            X1 = alpha_pos - A1 * D_alpha

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A2 = 2.0 * a * r1 - a
            C2 = 2.0 * r2
            D_beta = np.abs(C2 * beta_pos - wolves[i])
            X2 = beta_pos - A2 * D_beta

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A3 = 2.0 * a * r1 - a
            C3 = 2.0 * r2
            D_delta = np.abs(C3 * delta_pos - wolves[i])
            X3 = delta_pos - A3 * D_delta

            candidate = np.clip((X1 + X2 + X3) / 3.0, lower, upper)
            cand_cost = pcb_trace_cost(candidate, start_pt, goal_pt, grid, num_waypoints)

            if cand_cost < fitness[i]:
                wolves[i] = candidate
                fitness[i] = cand_cost

        # Update Alpha, Beta and Delta
        sorted_idx = np.argsort(fitness)
        if fitness[sorted_idx[0]] < alpha_score:
            alpha_score = float(fitness[sorted_idx[0]])
            alpha_pos = wolves[sorted_idx[0]].copy()
        if fitness[sorted_idx[1]] < beta_score:
            beta_score = float(fitness[sorted_idx[1]])
            beta_pos = wolves[sorted_idx[1]].copy()
        if fitness[sorted_idx[2]] < delta_score:
            delta_score = float(fitness[sorted_idx[2]])
            delta_pos = wolves[sorted_idx[2]].copy()

        history.append(alpha_score)

    best_route = np.vstack([start_pt, alpha_pos.reshape(num_waypoints, 2), goal_pt])
    return best_route, alpha_score, history


best_trace, best_cost, conv_history = gwo_pcb_routing(
    pcb_grid, pad_start, pad_goal, num_waypoints=8, n_wolves=35, max_iter=180
)

print(f"Best Trace Cost: {best_cost:.2f}")
print("Trace Waypoints (row, col):\n", np.round(best_trace, 1))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.imshow(pcb_grid, cmap="PuBu", origin="upper")
ax1.plot(best_trace[:, 1], best_trace[:, 0], "-o", color="#d95f02", linewidth=2.3, markersize=5, label="GWO Trace")
ax1.scatter([pad_start[1]], [pad_start[0]], c="#1b9e77", s=95, edgecolors="black", zorder=5, label="Start Pad")
ax1.scatter([pad_goal[1]], [pad_goal[0]], c="#ffd92f", s=95, edgecolors="black", zorder=5, label="Goal Pad")
ax1.set_title("PCB Trace Routing Optimization (GWO)")
ax1.set_xlabel("Board X (Grid Columns)")
ax1.set_ylabel("Board Y (Grid Rows)")
ax1.legend(loc="upper left")

ax2.plot(conv_history, color="#1f4e78", linewidth=2)
ax2.set_title("GWO Convergence Curve")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("Trace Cost (Length + Penalties)")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("../Output/5_GreyWolfOptimiser_graph.png")
plt.show()
