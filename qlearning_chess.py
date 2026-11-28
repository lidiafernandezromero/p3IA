"""
Practical 3 - Exercici 2: Q-learning sobre el tauler d'escacs (rei blanc + torre blanca vs rei negre).
Estat = (rei blanc, torre blanca, rei negre), cada peça com a (fila, columna), fila 0 = fila 8 del tauler.
Inici: rei blanc a e1, torre blanca a a1, rei negre a e8. Només mouen les blanques.
Objectiu: escac i mat al rei negre.
Accions: 0-7 = moure el rei en una de les 8 direccions; 8-35 = moure la torre (4 direccions x 1..7 caselles).
Les accions il.legals (surten del tauler, caselles ocupades o ateses...) no es poden triar.
Autores: Lidia i Maria
"""
import random
import numpy as np

SIZE = 8
START = ((7, 4), (7, 0), (0, 4))  # white king e1, white rook a1, black king e8
DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
DIRS4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
N_ACTIONS = 8 + 4 * 7
FILES = "abcdefgh"


def sq(p):
    return f"{FILES[p[1]]}{SIZE - p[0]}"


def inside(p):
    return 0 <= p[0] < SIZE and 0 <= p[1] < SIZE


def adjacent(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1


def action_name(a, state):
    if a < 8:
        d = DIRS8[a]
        k = state[0]
        return f"K {sq(k)}->{sq((k[0] + d[0], k[1] + d[1]))}"
    d = DIRS4[(a - 8) // 7]
    n = (a - 8) % 7 + 1
    r = state[1]
    return f"R {sq(r)}->{sq((r[0] + d[0] * n, r[1] + d[1] * n))}"


# ---CHESS RULES---

# squares attacked by the rook (sliding, blocked by other pieces)
def rook_attacks(rook, blockers):
    res = set()
    for d in DIRS4:
        p = (rook[0] + d[0], rook[1] + d[1])
        while inside(p):
            res.add(p)
            if p in blockers:
                break
            p = (p[0] + d[0], p[1] + d[1])
    return res


# is the black king in check?
def in_check(state):
    wk, wr, bk = state
    return bk in rook_attacks(wr, {wk})


# legal moves of the black king (used only to detect checkmate / stalemate)
def black_has_moves(state):
    wk, wr, bk = state
    for d in DIRS8:
        t = (bk[0] + d[0], bk[1] + d[1])
        if not inside(t) or adjacent(t, wk) or t == wk:
            continue
        if t == wr:  # capture the rook, only if it is not protected by the white king
            if not adjacent(wr, wk):
                return True
            continue
        # the rook attacks t (the black king itself does not block the line once it moves)
        if t in rook_attacks(wr, {wk}):
            continue
        return True
    return False


def is_checkmate(state):
    return in_check(state) and not black_has_moves(state)


def is_stalemate(state):
    return not in_check(state) and not black_has_moves(state)


# result of the action in the given state (None if illegal)
def apply_action(state, a):
    wk, wr, bk = state
    if a < 8:
        d = DIRS8[a]
        t = (wk[0] + d[0], wk[1] + d[1])
        if not inside(t) or t == wr or adjacent(t, bk):
            return None
        return (t, wr, bk)
    d = DIRS4[(a - 8) // 7]
    n = (a - 8) % 7 + 1
    # the rook slides: all the squares in between must be free
    for i in range(1, n + 1):
        p = (wr[0] + d[0] * i, wr[1] + d[1] * i)
        if not inside(p) or p == wk or p == bk:
            return None
    return (wk, (wr[0] + d[0] * n, wr[1] + d[1] * n), bk)


def legal_actions(state):
    return [a for a in range(N_ACTIONS) if apply_action(state, a) is not None]


# ---REWARDS---
# -1 everywhere, 100 at checkmate.
def reward_a(state):
    return 100 if is_checkmate(state) else -1


# more accurate reward, the heuristic of the A* of P1:
# h = min over the 5 possible checkmate positions (black king at e8; rook on a8, b8, c8, g8 or h8; white king at e6)
# of (king Chebyshev distance + rook distance: 0 if on the target, 1 if same row/column, 2 otherwise).
# reward = -h, 100 at checkmate.
MATES = [((0, c), (2, 4)) for c in (0, 1, 2, 6, 7)]  # (rook, white king)


def heuristic(state):
    wk, wr, _ = state
    best = float("inf")
    for goal_r, goal_k in MATES:
        h_king = max(abs(wk[0] - goal_k[0]), abs(wk[1] - goal_k[1]))
        if wr == goal_r:
            h_rook = 0
        elif wr[0] == goal_r[0] or wr[1] == goal_r[1]:
            h_rook = 1
        else:
            h_rook = 2
        best = min(best, h_king + h_rook)
    return best


def reward_b(state):
    return 100 if is_checkmate(state) else -heuristic(state)


# ---ENVIRONMENT---

# adds stochasticity to the action. For the drunken sailor.
# With probability 1-p_intended the action is replaced by another legal one chosen at random.
def step(state, action, reward_fn, p_intended=1.0):
    if random.random() > p_intended:
        others = [a for a in legal_actions(state) if a != action]
        if others:
            action = random.choice(others)

    next_state = apply_action(state, action)
    done = is_checkmate(next_state) or is_stalemate(next_state)  # stalemate = draw, the game ends
    return next_state, reward_fn(next_state), done


# Path followed by the greedy policy (always the best legal action of the Q-table)
def greedy_action(Q, s):
    legal = legal_actions(s)
    q = Q.get(s)
    if q is None:
        return random.choice(legal)
    return max(legal, key=lambda a: q[a])


def greedy_path(Q, max_steps=30):
    s = START
    path, acts = [s], []
    for _ in range(max_steps):
        a = greedy_action(Q, s)
        acts.append(action_name(a, s))
        s = apply_action(s, a)
        path.append(s)
        if is_checkmate(s) or is_stalemate(s):
            break
    return path, acts


# ----Q LEARNING-----

def q_learning(reward_fn, alpha=0.1, gamma=0.9, epsilon=0.2, p_intended=1.0,
               max_episodes=60000, max_steps=300, stable_needed=20, threshold=0.1,
               snap_every=100):

    # Q-table as a dictionary: only the visited states are stored (64^3 states would be too many).
    Q = {}
    snapshots = {}  # episode -> copy of Q (to print the intermediate Q-tables)
    path_lens = {}  # episode -> number of moves of the greedy path (30 = no checkmate reached)

    stable = 0
    converged = False

    for ep in range(1, max_episodes + 1):
        s = START
        change = 0.0  # biggest change of any Q-value during the episode

        for t in range(max_steps):
            q = Q.setdefault(s, np.zeros(N_ACTIONS))
            legal = legal_actions(s)

            # epsilon-greedy among the legal actions
            if random.random() < epsilon:
                a = random.choice(legal)
            else:
                best = max(q[a2] for a2 in legal)
                a = random.choice([a2 for a2 in legal if q[a2] == best])  # random tie-break

            ns, r, done = step(s, a, reward_fn, p_intended)

            # Q-learning update
            if done:
                target = r
            else:
                qn = Q.get(ns)
                target = r + gamma * (max(qn[a2] for a2 in legal_actions(ns)) if qn is not None else 0.0)

            delta = alpha * (target - q[a])
            q[a] += delta
            change = max(change, abs(delta))

            s = ns
            if done:
                break

        if ep == 1 or ep % snap_every == 0:
            snapshots[ep] = {k: v.copy() for k, v in Q.items()}
            path_lens[ep] = len(greedy_path(Q)[1]) if is_checkmate(greedy_path(Q)[0][-1]) else 30

        # CONVERGENCE CHECK (same as in the grid): biggest change < threshold during stable_needed episodes in a row.
        if change < threshold:
            stable += 1
        else:
            stable = 0
        if stable >= stable_needed:
            converged = True
            break

    n = ep
    snapshots[n] = {k: v.copy() for k, v in Q.items()}
    return Q, snapshots, n, converged, path_lens


#---OUTPUT---

# Prints the Q-values of the states of the final greedy path (the whole table has too many states)
def print_q(Qs, path, title, file):
    print(f"\n--- {title} ---", file=file)
    print(f"({len(Qs)} states visited so far. Q-values of the states of the final greedy path)", file=file)
    for s in path[:-1]:
        q = Qs.get(s, np.zeros(N_ACTIONS))
        legal = legal_actions(s)
        best = max(legal, key=lambda a: q[a])
        top = sorted(legal, key=lambda a: -q[a])[:3]
        print(f"  WK {sq(s[0])} WR {sq(s[1])} BK {sq(s[2])} | best: {action_name(best, s):10} Q={q[best]:8.2f} | " +
              " ; ".join(f"{action_name(a, s)}={q[a]:.2f}" for a in top), file=file)


def run_experiment(name, reward_fn, file, **params):
    print("=" * 70, file=file)
    print(name, params, file=file)
    print("=" * 70, file=file)

    Q, snaps, n, converged, path_lens = q_learning(reward_fn, **params)
    path, acts = greedy_path(Q)

    # Print the first, two intermediate and the final Q-table.
    eps = sorted(snaps)
    def closest(target):
        return min(eps, key=lambda e: abs(e - target))
    for label, ep in [("First Q-table", 1),
                      ("Intermediate Q-table 1", closest(n // 3)),
                      ("Intermediate Q-table 2", closest(2 * n // 3)),
                      ("Final Q-table", n)]:
        print_q(snaps[ep], path, f"{label} (episode {ep})", file)

    print("\nLearned path:", [(sq(a), sq(b), sq(c)) for a, b, c in path], file=file)
    print("Actions:", acts, file=file)
    print("Moves to checkmate:", len(acts), "| checkmate reached:", is_checkmate(path[-1]), file=file)
    print("Episodes run:", n, file=file)
    # first checked episode from which the greedy path is always the final one (stable policy)
    stable_ep = n
    for e in sorted(path_lens, reverse=True):
        if path_lens[e] != len(acts):
            break
        stable_ep = e
    print("Greedy policy stable (checked every 100 episodes) since episode", stable_ep, file=file)
    if converged:
        print("Converged at episode", n, file=file)
    else:
        print("Did NOT converge within the maximum number of episodes", file=file)
    return n, len(acts)


# ---MAIN----
if __name__ == "__main__":

    random.seed(0)
    P = dict(alpha=0.1, gamma=0.9, epsilon=0.2)

    with open("resultats_chess.txt", "w", encoding="utf-8") as file:

        # 2a) Deterministic, reward -1 / 100.
        run_experiment("2a) Reward -1 / 100 (deterministic)", reward_a, file, **P)

        # 2b) Deterministic, heuristic reward.
        run_experiment("2b) Heuristic reward (deterministic)", reward_b, file, **P)

        # 2c) Drunken sailor: only 99% of the intended moves are taken.
        run_experiment("2c) Drunken sailor, reward -1 / 100", reward_a, file, p_intended=0.99, **P)

        run_experiment("2c) Drunken sailor, heuristic reward", reward_b, file, p_intended=0.99, **P)

    print("All results have been saved in resultats_chess.txt")
