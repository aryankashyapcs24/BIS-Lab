#Gene Expression Algorithm
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

target_expression = 120.0   # Desired target expression level
basal_leak = 2.0            # Background leaky expression
burden_coeff = 0.015        # Metabolic burden weight

# Bounds for each gene parameter
param_bounds = np.array([
    [0.5, 10.0],   # Promoter strength
    [0.2, 8.0],    # RBS / enhancer gain
    [0.0, 2.5],    # Negative feedback / attenuation factor
    [1.0, 6.0],    # Gene copy / plasmid factor
])
dim = len(param_bounds)
lower = param_bounds[:, 0]
upper = param_bounds[:, 1]


def express_phenotype(chrom):
    p_str, rbs_gain, fb_gain, copy_num = chrom
    drive = p_str * rbs_gain * copy_num
    attenuation = 1.0 + fb_gain * (drive / (drive + 25.0))
    expr_level = basal_leak + (drive / attenuation) * (120.0 / (drive + 45.0)) * 8.0
    return float(expr_level)


def targeting_fitness(chrom):
    expr = express_phenotype(chrom)
    tracking_error = abs(expr - target_expression)
    squared_error = ((expr - target_expression) / max(target_expression, 1.0)) ** 2 * 100.0
    burden_cost = burden_coeff * expr
    return float(tracking_error + squared_error + burden_cost), expr


def gene_expression_algorithm(
    pop_size=50,
    generations=140,
    crossover_rate=0.8,
    base_mutation_rate=0.25,
    elite_count=3,
):
    pop = np.random.uniform(lower, upper, size=(pop_size, dim))
    fitness = np.zeros(pop_size, dtype=float)
    expressions = np.zeros(pop_size, dtype=float)

    for i in range(pop_size):
        fitness[i], expressions[i] = targeting_fitness(pop[i])

    best_idx = int(np.argmin(fitness))
    best_chrom = pop[best_idx].copy()
    best_fit = float(fitness[best_idx])
    best_expr = float(expressions[best_idx])

    best_fit_hist = [best_fit]
    best_expr_hist = [best_expr]
    mean_expr_hist = [float(np.mean(expressions))]

    for gen in range(generations):
        # Adaptive mutation
        progress = gen / max(generations - 1, 1)
        mut_scale = (0.25 * (1.0 - progress) + 0.03 * progress) * (upper - lower)

        next_pop = np.zeros_like(pop)

        # Elitism
        elite_indices = np.argsort(fitness)[:elite_count]
        for e_i, src_idx in enumerate(elite_indices):
            next_pop[e_i] = pop[src_idx].copy()

        for i in range(elite_count, pop_size):
            # Tournament selection
            cands = np.random.choice(pop_size, size=3, replace=False)
            p1 = pop[cands[np.argmin(fitness[cands])]]

            cands2 = np.random.choice(pop_size, size=3, replace=False)
            p2 = pop[cands2[np.argmin(fitness[cands2])]]

            # Crossover
            if np.random.rand() < crossover_rate:
                alpha = np.random.rand(dim)
                child = alpha * p1 + (1.0 - alpha) * p2
            else:
                child = p1.copy()

            # Mutation
            mut_mask = np.random.rand(dim) < base_mutation_rate
            noise = np.random.normal(0.0, mut_scale, size=dim)
            child = np.where(mut_mask, child + noise, child)
            next_pop[i] = np.clip(child, lower, upper)

        pop = next_pop
        for i in range(pop_size):
            fitness[i], expressions[i] = targeting_fitness(pop[i])

        curr_best_idx = int(np.argmin(fitness))
        if fitness[curr_best_idx] < best_fit:
            best_fit = float(fitness[curr_best_idx])
            best_chrom = pop[curr_best_idx].copy()
            best_expr = float(expressions[curr_best_idx])

        best_fit_hist.append(best_fit)
        best_expr_hist.append(best_expr)
        mean_expr_hist.append(float(np.mean(expressions)))

    return best_chrom, best_fit, best_expr, best_fit_hist, best_expr_hist, mean_expr_hist


best_genes, best_score, final_expr, fit_hist, expr_hist, mean_expr_hist = gene_expression_algorithm(
    pop_size=50,
    generations=140,
    crossover_rate=0.8,
    base_mutation_rate=0.25,
    elite_count=3,
)

param_names = ["Promoter Strength", "RBS/Enhancer Gain", "Feedback Gain", "Copy Factor"]
print(f"Target Expression Level : {target_expression:.2f}")
print(f"Achieved Expression Level: {final_expr:.2f} (Error: {abs(final_expr - target_expression):.2f})")
print(f"Best Objective Score    : {best_score:.4f}")
print("Optimized Regulatory Genes:")
for name, val in zip(param_names, best_genes):
    print(f"  - {name}: {val:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(expr_hist, label="Best Candidate Expression", color="#1b7837", linewidth=2.2)
ax1.plot(mean_expr_hist, label="Population Mean Expression", color="#762a83", linewidth=1.6, linestyle="--")
ax1.axhline(target_expression, color="#d95f02", linestyle=":", linewidth=2, label=f"Target ({target_expression})")
ax1.set_title("Expression Level Convergence Toward Target")
ax1.set_xlabel("Generation")
ax1.set_ylabel("Expression Level (a.u.)")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(fit_hist, color="#1f4e78", linewidth=2.2)
ax2.set_title("Targeting Cost Convergence")
ax2.set_xlabel("Generation")
ax2.set_ylabel("Objective Cost (Error + Burden)")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("../Output/7_GeneExpressionAlgorithm_graph.png")
plt.show()
