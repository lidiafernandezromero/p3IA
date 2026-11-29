"""
Practical 3 - Exercise 2f (voluntary): drunken sailor on the second P1 configuration
(white king on (7,7) instead of (7,4)) and search for the best alpha / gamma / epsilon combination.
Authors: Lidia and Maria
"""
import random
from multiprocessing import Pool
import qlearning_chess as c

P_INTENDED = 0.99
MAX_EPISODES = 30000
SEEDS = [1, 2, 3]

# parameter combinations to try (the first one is the one used in the previous exercises)
COMBOS = [(a, g, e) for a in (0.05, 0.1, 0.3) for g in (0.8, 0.9, 0.99) for e in (0.1, 0.2, 0.4)]


def run(args):
    (alpha, gamma, eps), seed = args
    c.init_board(king=(7, 7), rook=(7, 0))   # second configuration: white king (7,7), white rook (7,0)
    random.seed(seed)
    Q, saved_tables, n, conv, path_lengths = c.q_learning(c.reward_b, alpha=alpha, gamma=gamma, epsilon=eps,
                                                p_intended=P_INTENDED, max_episodes=MAX_EPISODES, save_every=100)
    final = len(c.greedy_path(Q)[1]) if c.is_checkmate(c.greedy_path(Q)[0][-1]) else 30
    # first checked episode from which the greedy policy gives always the final path length
    stable = n
    for e in sorted(path_lengths, reverse=True):
        if path_lengths[e] != final:
            break
        stable = e
    return (alpha, gamma, eps), seed, final, stable, n, conv


if __name__ == "__main__":
    jobs = [(cmb, s) for cmb in COMBOS for s in SEEDS]
    with Pool() as pool:
        res = pool.map(run, jobs)

    best_len = min(r[2] for r in res)
    with open("resultats_chess_config2.txt", "w", encoding="utf-8") as f:
        print(f"Second configuration: WK (7,7), WR (7,0), BK (0,4). Drunken sailor p={P_INTENDED}, heuristic reward, "
        f"max {MAX_EPISODES} episodes, seeds {SEEDS}", file=f)
        print(f"Shortest checkmate found in any run: {best_len} moves\n", file=f)
        print("alpha gamma eps | optimal runs | mean episodes until policy stable (runs reaching optimal) | strict convergence", file=f)
        rows = []
        for cmb in COMBOS:
            rs = [r for r in res if r[0] == cmb]
            ok = [r for r in rs if r[2] == best_len]
            mean_st = sum(r[3] for r in ok) / len(ok) if ok else float("inf")
            rows.append((cmb, len(ok), mean_st, sum(r[5] for r in rs)))
            print(f"{cmb[0]:5} {cmb[1]:5} {cmb[2]:4} | {len(ok)}/{len(rs)} | "
                  f"{mean_st:8.0f} | {sum(r[5] for r in rs)}/{len(rs)}", file=f)
        print("\nBest combinations (most optimal runs, then fewest episodes):", file=f)
        for cmb, k, m, cv in sorted(rows, key=lambda x: (-x[1], x[2]))[:5]:
            print(f"  alpha={cmb[0]} gamma={cmb[1]} eps={cmb[2]}: {k}/{len(SEEDS)} optimal, ~{m:.0f} episodes", file=f)
    print("saved in resultats_chess_config2.txt")
