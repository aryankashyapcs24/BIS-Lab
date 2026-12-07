#Parallel Cellular Algorithm
import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

np.random.seed(42)

# Combinatorial genetic screen (40 candidate genes)
n_genes = 40
k_combo = 3

# Single-gene baseline fitness
single_fitness = np.clip(np.random.normal(0.95, 0.08, size=n_genes), 0.5, 1.1)

# Hidden epistatic gene sets
true_epistatic_sets = {
    (3, 14, 27): -0.78,
    (8, 19, 33): -0.65,
    (2, 11, 36): +0.52,
    (6, 22, 31): -0.58,
}


def evaluate_combination(combo_tuple):
    genes = tuple(sorted(combo_tuple))
    expected_additive = float(np.mean([single_fitness[g] for g in genes]))

    epistasis = 0.0
    for target_set, effect in true_epistatic_sets.items():
        overlap = len(set(genes).intersection(set(target_set)))
        if overlap == len(target_set):
            epistasis += effect
        elif overlap == len(target_set) - 1:
            epistasis += 0.25 * effect

    micro_signal = 0.05 * np.sin(sum(genes) * 0.37)
    observed_viability = np.clip(expected_additive + epistasis + micro_signal, 0.0, 1.5)

    eps_score = observed_viability - expected_additive
    fitness_score = abs(eps_score) + (0.20 * max(0.0, -eps_score))
    return fitness_score, observed_viability, eps_score


def repair_combo(vec, n_genes, k_combo):
    clipped = np.clip(np.rint(vec).astype(int), 0, n_genes - 1)
    unique_genes = list(dict.fromkeys(clipped.tolist()))
    while len(unique_genes) < k_combo:
        cand = int(np.random.randint(0, n_genes))
        if cand not in unique_genes:
            unique_genes.append(cand)
    return np.array(sorted(unique_genes[:k_combo]), dtype=int)


def parallel_cellular_algorithm(
    n_genes=40,
    k_combo=3,
    grid_rows=8,
    grid_cols=8,
    generations=60,
    mutation_rate=0.25,
    max_workers=4,
):
    pop = np.zeros((grid_rows, grid_cols, k_combo), dtype=int)
    for r in range(grid_rows):
        for c in range(grid_cols):
            pop[r, c] = np.sort(np.random.choice(n_genes, size=k_combo, replace=False))

    scores = np.zeros((grid_rows, grid_cols), dtype=float)
    best_history = []
    mean_history = []

    def eval_grid(grid_arr):
        coords = [(r, c) for r in range(grid_rows) for c in range(grid_cols)]
        combos = [tuple(grid_arr[r, c].tolist()) for r, c in coords]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(evaluate_combination, combos))
        sc_grid = np.zeros((grid_rows, grid_cols), dtype=float)
        for (r, c), (sc, _, _) in zip(coords, results):
            sc_grid[r, c] = sc
        return sc_grid

    scores = eval_grid(pop)
    best_history.append(float(np.max(scores)))
    mean_history.append(float(np.mean(scores)))

    for _ in range(generations):
        next_pop = pop.copy()

        for r in range(grid_rows):
            for c in range(grid_cols):
                # Moore neighbourhood (toroidal grid)
                neighbors = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr = (r + dr) % grid_rows
                        nc = (c + dc) % grid_cols
                        neighbors.append((scores[nr, nc], pop[nr, nc]))

                best_nb_score, best_nb_genes = max(neighbors, key=lambda x: x[0])

                if best_nb_score >= scores[r, c]:
                    mask = np.random.rand(k_combo) < 0.5
                    child = np.where(mask, best_nb_genes, pop[r, c])
                else:
                    child = pop[r, c].copy()

                # Mutation
                for idx in range(k_combo):
                    if np.random.rand() < mutation_rate:
                        shift = int(np.random.choice([-3, -2, -1, 1, 2, 3]))
                        child[idx] += shift

                next_pop[r, c] = repair_combo(child, n_genes, k_combo)

        pop = next_pop
        scores = eval_grid(pop)
        best_history.append(float(np.max(scores)))
        mean_history.append(float(np.mean(scores)))

    unique_found = {}
    for r in range(grid_rows):
        for c in range(grid_cols):
            key = tuple(pop[r, c].tolist())
            if key not in unique_found:
                sc, viab, eps = evaluate_combination(key)
                unique_found[key] = (sc, viab, eps)

    ranked = sorted(unique_found.items(), key=lambda kv: kv[1][0], reverse=True)
    return pop, scores, ranked, best_history, mean_history


final_grid, final_scores, top_hits, best_hist, mean_hist = parallel_cellular_algorithm(
    n_genes=n_genes,
    k_combo=k_combo,
    grid_rows=8,
    grid_cols=8,
    generations=60,
    mutation_rate=0.25,
    max_workers=4,
)

print("Top Candidate Gene Combinations (Genes, Interaction Score, Viability, Epistasis):")
for genes, (sc, viab, eps) in top_hits[:6]:
    print(f"  Genes {genes}: score={sc:.3f}, viability={viab:.3f}, epistasis={eps:+.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

im = ax1.imshow(final_scores, cmap="viridis", origin="upper")
ax1.set_title("Cellular Grid Interaction Scores (Final Generation)")
ax1.set_xlabel("Grid Column")
ax1.set_ylabel("Grid Row")
for r in range(final_scores.shape[0]):
    for c in range(final_scores.shape[1]):
        lbl = "-".join(str(g) for g in final_grid[r, c])
        ax1.text(c, r, lbl, ha="center", va="center", color="white", fontsize=6.5)
plt.colorbar(im, ax=ax1, label="Interaction Score")

ax2.plot(best_hist, label="Best Cell Score", color="#b2182b", linewidth=2.2)
ax2.plot(mean_hist, label="Mean Grid Score", color="#2166ac", linewidth=2, linestyle="--")
ax2.set_title("Parallel Cellular Convergence Across Generations")
ax2.set_xlabel("Generation")
ax2.set_ylabel("Interaction Score")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("../Output/6_ParallelCellularAlgorithm_graph.png")
plt.show()
