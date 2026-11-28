"""Figures of the chess part (board with the learned path and Q-table of the final path), from resultats_chess.txt"""
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

txt = open("resultats_chess.txt", encoding="utf-8").read()
block = txt[txt.index("2b)"):txt.index("2c)")]

# ---Figure: board with the path of 2b---
path = eval(re.search(r"Learned path: (\[.*\])", block).group(1))
col = lambda s: "abcdefgh".index(s[0]); row = lambda s: int(s[1]) - 1

def board(ax, state, title):
    for r in range(8):
        for c in range(8):
            ax.add_patch(Rectangle((c, r), 1, 1, color="#b58863" if (r + c) % 2 == 0 else "#f0d9b5"))
    for name, sqr, colr in zip(("K", "R", "k"), state, ("#1f6fb2", "#1f6fb2", "#c0392b")):
        ax.text(col(sqr) + .5, row(sqr) + .5, name, ha="center", va="center", fontsize=17, fontweight="bold",
                color="white", bbox=dict(boxstyle="circle", fc=colr, ec="none"))
    ax.set_xlim(0, 8); ax.set_ylim(0, 8); ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    ax.set_xticks([i + .5 for i in range(8)], list("abcdefgh"), fontsize=8)
    ax.set_yticks([i + .5 for i in range(8)], list("12345678"), fontsize=8)
    ax.tick_params(length=0)

fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.8))
board(axs[0], path[0], "Start")
board(axs[1], path[-1], "Checkmate (6 moves)")
kp = [path[0][0]] + [s[0] for s in path[2:]]
for a, b in zip(kp, kp[1:]):
    axs[1].annotate("", xy=(col(b) + .5, row(b) + .5), xytext=(col(a) + .5, row(a) + .5),
                    arrowprops=dict(arrowstyle="->", color="#1f6fb2", lw=1.8, shrinkA=9, shrinkB=9))
axs[1].annotate("", xy=(col(path[1][1]) + .5, row(path[1][1]) + .5), xytext=(col(path[0][1]) + .5, row(path[0][1]) + .5),
                arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.8, ls="--", shrinkA=9, shrinkB=9))
fig.text(.5, .01, "K = white king, R = white rook, k = black king. Blue: king path; green: rook move (first move).",
         ha="center", fontsize=8)
plt.tight_layout(rect=(0, .04, 1, 1))
plt.savefig("figures/chess_board.png", dpi=170)

# ---Figure: Q-table of the final path (2b)---
fin = block[block.index("Final Q-table"):]
rows = []
for l in fin.splitlines():
    m = re.match(r"\s+WK (\w\d) WR (\w\d) BK (\w\d) \| best: (.+?)\s+Q=\s*([\d.-]+) \| (.*)", l)
    if m:
        alts = [x.strip() for x in m.group(6).split(" ; ")][1:3]
        rows.append([f"({m.group(1)}, {m.group(2)}, {m.group(3)})", m.group(4), m.group(5), "   ".join(alts)])
fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(rows) + 0.9)); ax.axis("off")
t = ax.table(cellText=rows, colLabels=["State", "Best action", "Q", "Next best Q-values"],
             loc="center", cellLoc="left", colWidths=[.2, .17, .09, .54])
t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.4)
for (r, c), cell in t.get_celld().items():
    if r == 0: cell.set_facecolor("#dfe6ee"); cell.set_text_props(fontweight="bold")
ax.set_title("Final Q-table of the states of the learned path (reward of the heuristic, episode 15951)", fontsize=9)
plt.savefig("figures/chess_qtable.png", dpi=170, bbox_inches="tight")
print(len(rows), "rows")
