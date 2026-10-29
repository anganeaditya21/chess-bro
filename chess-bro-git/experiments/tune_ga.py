"""Unit 3: Genetic Algorithm vs Random Search for hyperparameter tuning.

Genes:
  band           float    [1.0, 3.0]
  max_step       float    [0.25, 1.0]
  every          integer  [2, 6]
  min_moves      integer  [3, 8]
  prior_sd       float    [1.0, 3.0]
  decided_weight float    [0.0, 1.0]

Fitness (MINIMISE):
  F = tracking_error + 1.0*abs(mean_score - 0.5) + 2.0*mean_abs_level_change_per_move
      + 0.5*(1 - recovered_fraction_in_switch_scenario)

Run from repo root:
  python experiments/tune_ga.py [--repeats 2] [--workers 3] [--out experiments/results/ga_log.csv]
"""
import argparse
import csv
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.simulate import _start_engine, play_game

GENE_BOUNDS = {
    "band": (1.0, 3.0, "float"),
    "max_step": (0.25, 1.0, "float"),
    "every": (2, 6, "int"),
    "min_moves": (3, 8, "int"),
    "prior_sd": (1.0, 3.0, "float"),
    "decided_weight": (0.0, 1.0, "float"),
}

DEFAULT_GENES = {
    "band": 2.0,
    "max_step": 0.5,
    "every": 3,
    "min_moves": 4,
    "prior_sd": 1.5,
    "decided_weight": 0.25,
}


def sample_random_genes(rng):
    genes = {}
    for name, (lo, hi, gtype) in GENE_BOUNDS.items():
        if gtype == "float":
            genes[name] = round(rng.uniform(lo, hi), 3)
        else:
            genes[name] = int(rng.randint(lo, hi))
    return genes


def mutate_genes(genes, rng, rate=0.2):
    mut = dict(genes)
    for name, (lo, hi, gtype) in GENE_BOUNDS.items():
        if rng.random() < rate:
            if gtype == "float":
                sigma = 0.10 * (hi - lo)
                val = mut[name] + rng.gauss(0, sigma)
                mut[name] = round(float(np.clip(val, lo, hi)), 3)
            else:
                step = rng.choice([-1, 1])
                val = mut[name] + step
                mut[name] = int(np.clip(val, lo, hi))
    return mut


def crossover_genes(p1, p2, rng):
    child = {}
    for name in GENE_BOUNDS:
        child[name] = p1[name] if rng.random() < 0.5 else p2[name]
    return child


def make_eval_jobs(genes, seeds):
    jobs = []
    gid = 0
    # 9 main games: humans {2, 5, 8} x offsets {-2, 0, 2}
    for h in [2, 5, 8]:
        for off in [-2, 0, 2]:
            ch = int(np.clip(h + off, 0, 9))
            jobs.append(("main", "custom", f"L{h}_off{off}", ("static", h), ch, gid, seeds[gid], genes))
            gid += 1
    # 3 switch games
    for s_idx in range(3):
        jobs.append(("switch", "custom", "L2to5", ("switch", 2, 5, 20), 3, gid, seeds[gid], genes))
        gid += 1
    return jobs


def compute_fitness(game_results):
    all_rows = [r for sublist in game_results for r in sublist]
    main_rows = [r for r in all_rows if r["exp"] == "main"]
    switch_rows = [r for r in all_rows if r["exp"] == "switch"]

    # 1. Tracking error from human move 15 on
    m15 = [abs(r["bot_level"] - r["human_level"]) for r in main_rows if r["move_idx"] >= 15]
    tracking_err = float(np.mean(m15)) if m15 else 1.0

    # 2. Score penalty
    scores = [sublist[0]["score"] for sublist in game_results if len(sublist) > 0]
    mean_score = float(np.mean(scores)) if scores else 0.5
    score_term = 1.0 * abs(mean_score - 0.5)

    # 3. Smoothness
    changes = []
    for sublist in game_results:
        bots = [r["bot_level"] for r in sublist]
        if len(bots) > 1:
            changes.extend(np.abs(np.diff(bots)))
    smoothness = float(np.mean(changes)) if changes else 0.0
    smooth_term = 2.0 * smoothness

    # 4. Recovered fraction in switch scenario
    switch_games = {}
    for r in switch_rows:
        switch_games.setdefault(r["game_id"], []).append(r)
    rec_count = 0
    for gid, g_rows in switch_games.items():
        rec = any(r["bot_level"] >= 4.0 for r in g_rows if r["move_idx"] >= 20)
        if rec:
            rec_count += 1
    total_sw = len(switch_games)
    rec_frac = (rec_count / total_sw) if total_sw > 0 else 0.0
    switch_term = 0.5 * (1.0 - rec_frac)

    F = tracking_err + score_term + smooth_term + switch_term
    return F, {
        "tracking_error": tracking_err,
        "mean_score": mean_score,
        "smoothness": smoothness,
        "recovered_fraction": rec_frac,
    }


def evaluate_individual(pool, genes, seeds):
    jobs = make_eval_jobs(genes, seeds)
    results = list(pool.imap_unordered(play_game, jobs))
    fitness, metrics = compute_fitness(results)
    return fitness, metrics


def run_random_search(pool, seeds, n_evals, rng):
    log = []
    best_fitness = float("inf")
    best_genes = None

    for ev_idx in range(n_evals):
        genes = sample_random_genes(rng)
        fit, m = evaluate_individual(pool, genes, seeds)
        if fit < best_fitness:
            best_fitness = fit
            best_genes = genes
        log.append({
            "eval_idx": ev_idx + 1,
            "generation": 0,
            "fitness": fit,
            "best_so_far": best_fitness,
            **m,
            **genes,
        })
    return best_genes, best_fitness, log


def run_ga(pool, seeds, pop_size, n_generations, rng):
    log = []
    best_so_far = float("inf")
    best_genes = None
    eval_count = 0

    # Initial population (Gen 0)
    population = [sample_random_genes(rng) for _ in range(pop_size)]
    pop_fitnesses = []

    print(f"  [GA] Evaluating Gen 0 ({pop_size} individuals)...")
    for ind in population:
        fit, m = evaluate_individual(pool, ind, seeds)
        eval_count += 1
        pop_fitnesses.append((fit, m, ind))
        if fit < best_so_far:
            best_so_far = fit
            best_genes = ind
        log.append({
            "eval_idx": eval_count,
            "generation": 0,
            "fitness": fit,
            "best_so_far": best_so_far,
            **m,
            **ind,
        })

    # Generations 1 .. n_generations - 1
    for gen in range(1, n_generations):
        print(f"  [GA] Gen {gen}/{n_generations - 1} (best so far: {best_so_far:.3f})...")
        # 1 Elite
        pop_fitnesses.sort(key=lambda x: x[0])
        next_pop = [pop_fitnesses[0]]  # keep elite with its evaluated fitness

        # Offspring: tournament selection + crossover + mutation
        while len(next_pop) < pop_size:
            # Tournament 3
            tourn1 = rng.sample(pop_fitnesses, min(3, len(pop_fitnesses)))
            tourn2 = rng.sample(pop_fitnesses, min(3, len(pop_fitnesses)))
            parent1 = min(tourn1, key=lambda x: x[0])[2]
            parent2 = min(tourn2, key=lambda x: x[0])[2]
            child = crossover_genes(parent1, parent2, rng)
            child = mutate_genes(child, rng, rate=0.2)

            fit, m = evaluate_individual(pool, child, seeds)
            eval_count += 1
            if fit < best_so_far:
                best_so_far = fit
                best_genes = child
            next_pop.append((fit, m, child))
            log.append({
                "eval_idx": eval_count,
                "generation": gen,
                "fitness": fit,
                "best_so_far": best_so_far,
                **m,
                **child,
            })
        pop_fitnesses = next_pop

    return best_genes, best_so_far, log


def make_heldout_jobs(genes, heldout_seed, games_per_main=5, games_switch=15):
    rng = random.Random(heldout_seed)
    jobs = []
    gid = 0
    # 9 main scenarios * 5 games = 45 games
    for h in [2, 5, 8]:
        for off in [-2, 0, 2]:
            ch = int(np.clip(h + off, 0, 9))
            for _ in range(games_per_main):
                jobs.append(("main", "custom", f"L{h}_off{off}", ("static", h), ch, gid, rng.randrange(10**9), genes))
                gid += 1
    # switch scenario * 15 games = 15 games
    for _ in range(games_switch):
        jobs.append(("switch", "custom", "L2to5", ("switch", 2, 5, 20), 3, gid, rng.randrange(10**9), genes))
        gid += 1
    return jobs


def evaluate_heldout(pool, genes, heldout_seed=999):
    jobs = make_heldout_jobs(genes, heldout_seed)
    results = list(pool.imap_unordered(play_game, jobs))
    all_rows = [r for sublist in results for r in sublist]
    main_rows = [r for r in all_rows if r["exp"] == "main"]

    # Tracking error per game from move 15 on
    game_track = []
    game_scores = []
    game_smooth = []
    for sublist in results:
        game_scores.append(sublist[0]["score"])
        m_rows = [r for r in sublist if r["exp"] == "main" and r["move_idx"] >= 15]
        if m_rows:
            game_track.append(np.mean([abs(r["bot_level"] - r["human_level"]) for r in m_rows]))
        bots = [r["bot_level"] for r in sublist]
        if len(bots) > 1:
            game_smooth.append(np.mean(np.abs(np.diff(bots))))

    return {
        "tracking_errors": game_track,
        "scores": game_scores,
        "smoothness": game_smooth,
    }


def boot_ci(arr, n_boot=2000):
    arr = np.asarray(arr, dtype=float)
    rng = np.random.default_rng(0)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_diff_ci(arr_a, arr_b, n_boot=2000):
    a = np.asarray(arr_a, dtype=float)
    b = np.asarray(arr_b, dtype=float)
    rng = np.random.default_rng(0)
    diffs = rng.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1) - \
            rng.choice(b, size=(n_boot, len(b)), replace=True).mean(axis=1)
    return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", default="experiments/results/ga_log.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n_pop = 10
    n_gen = 6
    n_evals = n_pop + (n_gen - 1) * (n_pop - 1)  # 10 + 5*9 = 55 evaluations

    print("=" * 60)
    print("UNIT 3: GENETIC ALGORITHM VS RANDOM SEARCH TUNING")
    print(f"Repeats: {args.repeats}, Workers: {args.workers}, Pop: {n_pop}, Gen: {n_gen}")
    print(f"Total evals per run: {n_evals} (12 games per eval)")
    print("=" * 60)

    all_logs = []
    ga_runs = []
    rs_runs = []

    t_start = time.time()
    with mp.Pool(args.workers, initializer=_start_engine) as pool:
        for rep in range(args.repeats):
            rep_seed = 100 + rep * 77
            rng = random.Random(rep_seed)
            eval_seeds = [rng.randrange(10**9) for _ in range(12)]

            print(f"\n--- REPEAT {rep + 1}/{args.repeats} (seed={rep_seed}) ---")

            # GA
            print("Starting Genetic Algorithm...")
            t0 = time.time()
            ga_best_genes, ga_best_fit, ga_log = run_ga(pool, eval_seeds, n_pop, n_gen, rng)
            print(f"GA finished in {time.time() - t0:.1f}s. Best fitness: {ga_best_fit:.3f}")
            print(f"  Best genes: {ga_best_genes}")
            for row in ga_log:
                row["method_type"] = "GA"
                row["repeat"] = rep + 1
            all_logs.extend(ga_log)
            ga_runs.append((ga_best_genes, ga_best_fit, ga_log))

            # Random Search
            print("Starting Random Search...")
            t0 = time.time()
            rs_best_genes, rs_best_fit, rs_log = run_random_search(pool, eval_seeds, n_evals, rng)
            print(f"Random Search finished in {time.time() - t0:.1f}s. Best fitness: {rs_best_fit:.3f}")
            print(f"  Best genes: {rs_best_genes}")
            for row in rs_log:
                row["method_type"] = "Random"
                row["repeat"] = rep + 1
            all_logs.extend(rs_log)
            rs_runs.append((rs_best_genes, rs_best_fit, rs_log))

        # Save CSV log
        fields = ["repeat", "method_type", "eval_idx", "generation", "fitness", "best_so_far",
                  "tracking_error", "mean_score", "smoothness", "recovered_fraction",
                  "band", "max_step", "every", "min_moves", "prior_sd", "decided_weight"]
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_logs)
        print(f"\nSaved evaluation logs to {args.out}")

        # Plot convergence
        plot_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "ga_convergence.png")
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)

        ga_matrix = np.array([[row["best_so_far"] for row in run[2]] for run in ga_runs])
        rs_matrix = np.array([[row["best_so_far"] for row in run[2]] for run in rs_runs])

        x = np.arange(1, n_evals + 1)
        plt.figure(figsize=(8, 5))
        plt.plot(x, ga_matrix.mean(axis=0), label="Genetic Algorithm (mean)", color="#1f77b4", lw=2)
        plt.plot(x, rs_matrix.mean(axis=0), label="Random Search (mean)", color="#ff7f0e", lw=2)
        if args.repeats > 1:
            plt.fill_between(x, ga_matrix.min(axis=0), ga_matrix.max(axis=0), color="#1f77b4", alpha=0.15)
            plt.fill_between(x, rs_matrix.min(axis=0), rs_matrix.max(axis=0), color="#ff7f0e", alpha=0.15)
        plt.title("Convergence Comparison: GA vs Random Search")
        plt.xlabel("Fitness Evaluations")
        plt.ylabel("Best-so-far Fitness (lower is better)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Saved convergence plot to {plot_path}")

        # Pick overall best GA and best RS
        best_ga = min(ga_runs, key=lambda x: x[1])[0]
        best_rs = min(rs_runs, key=lambda x: x[1])[0]
        print(f"\nOverall Best GA Genes: {best_ga}")
        print(f"Overall Best Random Search Genes: {best_rs}")

        # Step 6: Held-out validation on 60 games
        print("\nEvaluating 60 held-out games per setting (Defaults vs Best-GA vs Best-Random)...")
        heldout_seed = 999
        res_defaults = evaluate_heldout(pool, DEFAULT_GENES, heldout_seed)
        res_ga = evaluate_heldout(pool, best_ga, heldout_seed)
        res_rs = evaluate_heldout(pool, best_rs, heldout_seed)

        # Print comparison table
        print("\n" + "=" * 80)
        print("HELD-OUT EVALUATION (60 games per setting, seed=999)")
        print("=" * 80)

        def get_summary(res):
            m_tr, lo_tr, hi_tr = boot_ci(res["tracking_errors"])
            scores = np.array(res["scores"])
            sc_diff = np.abs(scores - 0.5)
            m_sc, lo_sc, hi_sc = boot_ci(sc_diff)
            m_sm, lo_sm, hi_sm = boot_ci(res["smoothness"])
            return (m_tr, lo_tr, hi_tr), (m_sc, lo_sc, hi_sc), (m_sm, lo_sm, hi_sm)

        def_tr, def_sc, def_sm = get_summary(res_defaults)
        ga_tr, ga_sc, ga_sm = get_summary(res_ga)
        rs_tr, rs_sc, rs_sm = get_summary(res_rs)

        diff_tr, dlo_tr, dhi_tr = boot_diff_ci(res_ga["tracking_errors"], res_defaults["tracking_errors"])
        diff_sc, dlo_sc, dhi_sc = boot_diff_ci(np.abs(np.array(res_ga["scores"]) - 0.5), np.abs(np.array(res_defaults["scores"]) - 0.5))

        print(f"{'Setting':<15} {'Tracking Error (mean [95% CI])':<32} {'|Score - 0.5|':<24} {'Smoothness':<24}")
        print("-" * 95)
        print(f"{'Defaults':<15} {def_tr[0]:.2f} [{def_tr[1]:.2f}, {def_tr[2]:.2f}]{'':<14} {def_sc[0]:.2f} [{def_sc[1]:.2f}, {def_sc[2]:.2f}]{'':<7} {def_sm[0]:.3f} [{def_sm[1]:.3f}, {def_sm[2]:.3f}]")
        print(f"{'Best GA':<15} {ga_tr[0]:.2f} [{ga_tr[1]:.2f}, {ga_tr[2]:.2f}]{'':<14} {ga_sc[0]:.2f} [{ga_sc[1]:.2f}, {ga_sc[2]:.2f}]{'':<7} {ga_sm[0]:.3f} [{ga_sm[1]:.3f}, {ga_sm[2]:.3f}]")
        print(f"{'Best Random':<15} {rs_tr[0]:.2f} [{rs_tr[1]:.2f}, {rs_tr[2]:.2f}]{'':<14} {rs_sc[0]:.2f} [{rs_sc[1]:.2f}, {rs_sc[2]:.2f}]{'':<7} {rs_sm[0]:.3f} [{rs_sm[1]:.3f}, {rs_sm[2]:.3f}]")

        print("\nDifference vs Defaults (Best GA - Defaults):")
        print(f"  Tracking error diff: {diff_tr:+.2f} [{dlo_tr:+.2f}, {dhi_tr:+.2f}]")
        print(f"  |Score - 0.5| diff:  {diff_sc:+.2f} [{dlo_sc:+.2f}, {dhi_sc:+.2f}]")

        # Step 7 Decision rule
        # ONLY change defaults if best-GA beats defaults with CI excluding 0 (i.e. dhi_tr < 0)
        ga_beats = (dhi_tr < 0.0)
        print("\nDecision on default hyperparameters:")
        if ga_beats:
            print(f"  PASS: Best GA statistically significantly outperforms defaults (CI {dlo_tr:+.2f} to {dhi_tr:+.2f} excludes 0).")
            print("  Action: Update code defaults to Best GA.")
        else:
            print(f"  KEEP DEFAULTS: Best GA difference CI [{dlo_tr:+.2f}, {dhi_tr:+.2f}] contains 0.")
            print("  Action: Retain current defaults in code as instructed.")

    print(f"\nStage 4 completed in {time.time() - t_start:.0f}s.")
    print("Done.")


if __name__ == "__main__":
    main()

