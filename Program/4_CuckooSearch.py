#Cuckoo Search
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gamma

np.random.seed(42)

# Warehouse layout (0 = free aisle, 1 = storage rack)
rows, cols = 30, 40
warehouse = np.zeros((rows, cols), dtype=int)

# Outer walls
warehouse[0, :] = 1
warehouse[-1, :] = 1
warehouse[:, 0] = 1
warehouse[:, -1] = 1

# Storage rack blocks
rack_blocks = [
    (5, 11, 6, 10),
    (5, 11, 15, 19),
    (5, 11, 24, 28),
    (16, 22, 6, 10),
    (16, 22, 15, 19),
    (16, 22, 24, 28),
]
for r1, r2, c1, c2 in rack_blocks:
    warehouse[r1:r2, c1:c2] = 1

start = (2.0, 2.0)       # (row, col)
goal = (27.0, 36.0)     # (row, col)


def segment_collision_cost(p1, p2, grid, samples=25):
    ys = np.linspace(p1[0], p2[0], samples)
    xs = np.linspace(p1[1], p2[1], samples)
    rr = np.clip(np.rint(ys).astype(int), 0, grid.shape[0] - 1)
    cc = np.clip(np.rint(xs).astype(int), 0, grid.shape[1] - 1)
    return float(np.sum(grid[rr, cc] == 1))


def path_cost(waypoints_flat, start_pt, goal_pt, grid, num_waypoints):
    pts = waypoints_flat.reshape(num_waypoints, 2)
    route = np.vstack([start_pt, pts, goal_pt])

    diffs = np.diff(route, axis=0)
    length = float(np.sum(np.linalg.norm(diffs, axis=1)))

    collisions = 0.0
    for i in range(len(route) - 1):
        collisions += segment_collision_cost(route[i], route[i + 1], grid)

    penalty_weight = 50.0
    return length + penalty_weight * collisions


def levy_flight(dim, beta=1.5):
    sigma_u = (
        gamma(1 + beta) * np.sin(np.pi * beta / 2)
        / (gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)
    u = np.random.normal(0.0, sigma_u, size=dim)
    v = np.random.normal(0.0, 1.0, size=dim)
    return u / (np.abs(v) ** (1 / beta))


def cuckoo_search_navigation(
    grid,
    start_pt,
    goal_pt,
    num_waypoints=6,
    n_nests=30,
    n_iter=150,
    pa=0.25,
    alpha_scale=0.05,
):
    dim = num_waypoints * 2
    lower = np.tile([1.0, 1.0], num_waypoints)
    upper = np.tile([grid.shape[0] - 2.0, grid.shape[1] - 2.0], num_waypoints)

    t = np.linspace(0.15, 0.85, num_waypoints)[:, None]
    base_line = (1 - t) * np.array(start_pt) + t * np.array(goal_pt)
    nests = np.zeros((n_nests, dim))
    for i in range(n_nests):
        init_pts = base_line + np.random.normal(0, 4.0, size=(num_waypoints, 2))
        nests[i] = np.clip(init_pts.ravel(), lower, upper)

    fitness = np.array([
        path_cost(n, start_pt, goal_pt, grid, num_waypoints) for n in nests
    ])
    best_idx = int(np.argmin(fitness))
    best_sol = nests[best_idx].copy()
    best_cost = float(fitness[best_idx])
    history = [best_cost]

    for _ in range(n_iter):
        # Levy flight
        idx = np.random.randint(0, n_nests)
        step = levy_flight(dim)
        step_size = alpha_scale * step * (nests[idx] - best_sol)
        new_sol = np.clip(nests[idx] + step_size, lower, upper)
        new_cost = path_cost(new_sol, start_pt, goal_pt, grid, num_waypoints)

        rand_idx = np.random.randint(0, n_nests)
        if new_cost < fitness[rand_idx]:
            nests[rand_idx] = new_sol
            fitness[rand_idx] = new_cost

        # Abandon fraction pa of worse nests
        abandon_mask = np.random.rand(n_nests, dim) < pa
        perm1 = np.random.permutation(n_nests)
        perm2 = np.random.permutation(n_nests)
        step_size_2 = np.random.rand(n_nests, dim) * (nests[perm1] - nests[perm2])
        abandoned_nests = np.clip(nests + step_size_2 * abandon_mask, lower, upper)

        for i in range(n_nests):
            if np.any(abandon_mask[i]):
                c = path_cost(abandoned_nests[i], start_pt, goal_pt, grid, num_waypoints)
                if c < fitness[i]:
                    nests[i] = abandoned_nests[i]
                    fitness[i] = c

        curr_best_idx = int(np.argmin(fitness))
        if fitness[curr_best_idx] < best_cost:
            best_cost = float(fitness[curr_best_idx])
            best_sol = nests[curr_best_idx].copy()

        history.append(best_cost)

    route = np.vstack([start_pt, best_sol.reshape(num_waypoints, 2), goal_pt])
    return route, best_cost, history


best_route, best_score, cost_history = cuckoo_search_navigation(
    warehouse, start, goal, num_waypoints=7, n_nests=35, n_iter=180, pa=0.25
)

print(f"Best Cost: {best_score:.2f}")
print("Waypoints (row, col):\n", np.round(best_route, 1))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.imshow(warehouse, cmap="Blues", origin="upper")
ax1.plot(best_route[:, 1], best_route[:, 0], "-o", color="crimson", linewidth=2.2, markersize=5, label="CS Path")
ax1.scatter([start[1]], [start[0]], c="limegreen", s=90, edgecolors="black", zorder=5, label="Start")
ax1.scatter([goal[1]], [goal[0]], c="gold", s=90, edgecolors="black", zorder=5, label="Goal")
ax1.set_title("Warehouse Robot Navigation (Cuckoo Search)")
ax1.set_xlabel("X (Aisle Columns)")
ax1.set_ylabel("Y (Aisle Rows)")
ax1.legend(loc="upper left")

ax2.plot(cost_history, color="navy", linewidth=2)
ax2.set_title("Convergence Curve")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("Path Cost (Length + Rack Penalty)")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("../Output/4_CuckooSearch_graph.png")
plt.show()
