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
import aichess

BK = [0, 4, 12]          # black king (does not move)
ai = None                # P1 simulator
START = None             # initial state
saved_successors = {}               # state -> list of successors (so they are not recalculated every time)


# Sets up the P1 board. First configuration: white king (7,4), white rook (7,0), black king (0,4).
def init_board(king=(7, 4), rook=(7, 0)):
    global ai, START, saved_successors
    TA = np.zeros((8, 8))
    TA[rook] = 2
    TA[king] = 6
    TA[BK[0]][BK[1]] = 12
    ai = aichess.Aichess(TA, True)
    START = to_tuple(ai.chess.board.currentStateW)
    saved_successors = {}

# ---STATES AND ACTIONS (with the P1 simulator)---


def to_tuple(estat):
    """List of lists -> sorted tuple: it can be used as a key of the Q-table."""
    return tuple(sorted(tuple(p) for p in estat))

# returns list of states reachable from s.
def successors(s):
    if s not in saved_successors:
        estat = [list(p) for p in s] # list of lists, to be used with the simulator
        ai.newBoardSim(estat + [BK]) # the simulator board needs to reflect state s
        #list of next states (each one is a list of 3 pieces, each piece is a list of 3 numbers:r,c,piece)
        nous = ai.getListNextStatesW(estat)
        #in the simulator of the p1, the black king can be captured, but we don't want that to be counted as a possible move
        # the first element of each successor is the piece that has moved; it cannot go to the black king
        saved_successors[s] = [to_tuple(n) for n in nous if n[0][:2] != BK[:2]]
    return saved_successors[s]


# uses the checkmate function of P1 (it needs the state as a list of lists)
def is_checkmate(s):
    return ai.isCheckMate([list(p) for p in s])


#--to make the output easier to understand--
# 1.Converts a position into a (row, column) format.
def sq(p):
    return f"({p[0]}, {p[1]})"

# 2.Gives a name to each possible movement.
#so it's in a readable format, example: "White rook: (7, 0) -> (7, 3)"
def move_name(s, ns):
    for a, b in zip(s, ns):
        if a != b:
            return f"White {'king' if a[2] == 6 else 'rook'}: {sq(a)} -> {sq(b)}"


# ---REWARDS---
# -1 everywhere, 100 at checkmate.
def reward_a(state):
    return 100 if is_checkmate(state) else -1


#  more accurate reward: the heuristic of the A* of P1 (aichess.h), 
# reward = -h, 100 at checkmate.
def reward_b(s):
    return 100 if is_checkmate(s) else -ai.h([list(p) for p in s])


# ---ENVIRONMENT---

# adds stochasticity to the action. For the drunken sailor.
# With probability 1-p_intended the action is replaced by another legal one chosen at random.
def step(s, ns, reward_fn, p_intended=1.0):
    # s = current state, ns = state we want to go to
    #if the intended move is not taken, choose another legal successor at random (if there is any)
    if random.random() > p_intended:
        others = [x for x in successors(s) if x != ns]
        if others:
            ns = random.choice(others)
    return ns, reward_fn(ns), is_checkmate(ns)


# Path followed by the greedy policy (always the best successor of the Q-table)
def greedy_next(Q, s):
    q = Q.get(s, {})  # Q-values of state s 
    # successor with the highest Q-value 
    return max(successors(s), key=lambda x: q.get(x, 0.0))

# Starting at START, always take the best move according to Q until checkmate
def greedy_path(Q, max_steps=30):
    s = START
    path, acts = [s], [] # path = list of states, acts = list of moves in text
    for _ in range(max_steps): 
        ns = greedy_next(Q, s)  # best next state according to Q
        acts.append(move_name(s, ns)) # we write the move (ex: "White rook: (7, 0) -> (0, 0)")
        s = ns  # we move to the new state
        path.append(s)  # and add it to the path
        if is_checkmate(s): # if it is checkmate, the game is over
            break
    return path, acts



# ----Q LEARNING-----

def q_learning(reward_fn, alpha=0.1, gamma=0.9, epsilon=0.2, p_intended=1.0,
               max_episodes=60000, max_steps=300, stable_needed=20, threshold=0.1,
               save_every=100):

    # Q-table as a dictionary: only the visited states are stored.
    Q = {}
    saved_tables = {}  # copy of Q at that episode (to print the Q-tables later)
    path_lengths = {}  # number of moves of the best path at that episode 

    stable = 0 # episodes in a row with small changes (for convergence check)
    converged = False

    # Each episode is one game: we start at the initial state and play until checkmate (or max_steps)
    for ep in range(1, max_episodes + 1):
        s = START
        change = 0.0  # biggest change of any Q-value during the episode

        # Each step is one move of the white pieces
        for t in range(max_steps):
            q = Q.setdefault(s, {})   # Q-values of state s (empty the first time we visit it)
            succ = successors(s)  # list of legal next states

            # 1. Choose the move (epsilon-greedy):
            # with probability epsilon explore (random move), otherwise take the best move
            if random.random() < epsilon:
                a = random.choice(succ) 
            else:
                # best = highest Q-value among the possible moves (non-visited moves have value 0)
                best = max(q.get(x, 0.0) for x in succ)
                a = random.choice([x for x in succ if q.get(x, 0.0) == best])  # if tie, pick one at random

            # 2. Do the move: we get the new state ns, the reward r and if the game has finished (checkmate)
            ns, r, done = step(s, a, reward_fn, p_intended)

            # 3. Update the Q-value with the Q-learning formula:
            #    Q(s,a) = Q(s,a) + alpha * (r + gamma * max Q(ns, .) - Q(s,a))
            if done:
                target = r   # checkmate: there is no future, only the reward
            else:
                qn = Q.get(ns, {})   # Q-values of the new state (0 if never visited)
                target = r + gamma * max(qn.get(x, 0.0) for x in successors(ns))

            delta = alpha * (target - q.get(a, 0.0))   # how much the Q-value changes
            q[a] = q.get(a, 0.0) + delta
            change = max(change, abs(delta))           # we keep the biggest change of the episode

            # 4. Move to the new state; if it is checkmate the episode is over
            s = ns
            if done:
                break

       # Every save_every episodes we save a copy of the Q-table and the length of the best path 
        if ep == 1 or ep % save_every == 0:
            saved_tables[ep] = {k: dict(v) for k, v in Q.items()}   # copy of Q at this moment
            p, acts = greedy_path(Q)
            path_lengths[ep] = len(acts) if is_checkmate(p[-1]) else 30

        # CONVERGENCE CHECK (same as in the grid): the biggest change is smaller than threshold
        # during stable_needed episodes in a row.
        if change < threshold:
            stable += 1
        else:
            stable = 0   # a big change: we start counting again
        if stable >= stable_needed:
            converged = True
            break

    # ep is the number of episodes played
    n = ep
    saved_tables[n] = {k: dict(v) for k, v in Q.items()} # we also save the final Q-table
    return Q, saved_tables, n, converged, path_lengths



#---OUTPUT---

# Prints the Q-values of the states of the final greedy path (the whole table has too many states)
def print_q(Qs, path, title, file):
    print(f"\n--- {title} ---", file=file)
    print(f"({len(Qs)} states visited so far. Q-values of the states of the final greedy path)", file=file)
    for s in path[:-1]:
        q = Qs.get(s, {})
        top = sorted(successors(s), key=lambda x: -q.get(x, 0.0))[:3]
        best = top[0]
        wr = next(p for p in s if p[2] == 2)
        wk = next(p for p in s if p[2] == 6)
        print(f"  WK {sq(wk)} WR {sq(wr)} BK {sq(BK)} | best: {move_name(s, best)} Q={q.get(best, 0.0):8.2f} | " +
              " ; ".join(f"{move_name(s, x)}={q.get(x, 0.0):.2f}" for x in top), file=file)


def run_experiment(name, reward_fn, file, **params):
    print("=" * 70, file=file)
    print(name, params, file=file)
    print("=" * 70, file=file)

    Q, saved_tables, n, converged, path_lengths = q_learning(reward_fn, **params)
    path, acts = greedy_path(Q)

    # Print the first, two intermediate and the final Q-table.
    eps = sorted(saved_tables)
    def closest(target):
        return min(eps, key=lambda e: abs(e - target))
    for label, ep in [("First Q-table", 1),
                      ("Intermediate Q-table 1", closest(n // 3)),
                      ("Intermediate Q-table 2", closest(2 * n // 3)),
                      ("Final Q-table", n)]:
        print_q(saved_tables[ep], path, f"{label} (episode {ep})", file)

    print("\nLearned path:", path, file=file)
    print("Actions:", acts, file=file)
    print("Moves to checkmate:", len(acts), "| checkmate reached:", is_checkmate(path[-1]), file=file)
    print("Episodes run:", n, file=file)
    # first checked episode from which the greedy path is always the final one (stable policy)
    stable_ep = n
    for e in sorted(path_lengths, reverse=True):
        if path_lengths[e] != len(acts):
            break
        stable_ep = e
    print("Greedy policy stable (checked every 100 episodes) since episode", stable_ep, file=file)
    if converged:
        print("Converged at episode", n, file=file)
    else:
        print("Did NOT converge within the maximum number of episodes", file=file)
    return n, len(acts)


# ----------MAIN----------
if __name__ == "__main__":

    init_board() # initialize the board with the first configuration
    random.seed(0) # so the results don't change every time we run the program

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
