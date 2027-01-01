"""Regenerates the README figures from the numbers reported in README.md."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).parent
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#b5b5b5"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 1. Trap rate by method
rows = [("BM25 (keyword search)", 18.2, GREY), ("E5 embedding (baseline)", 14.1, GREY),
        ('E5 + "don\'t match other domains" instruction', 13.9, GREY),
        ("Baseline + graph walk (HippoRAG-style)", 12.5, ORANGE),
        ("Baseline + merged sector nodes", 9.7, ORANGE),
        ("Domain written into the text", 9.0, BLUE),
        ("Baseline + domain score", 8.5, BLUE),
        ("Baseline + domain score (fixed sector list)", 7.7, BLUE),
        ("Domain gate (drop other domains)", 7.0, BLUE)]
fig, ax = plt.subplots(figsize=(8.2, 4.4))
y = range(len(rows))[::-1]
ax.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
for yi, (_, v, _) in zip(y, rows): ax.text(v + 0.25, yi, f"{v:.1f}%", va="center", fontsize=10, color=INK)
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows])
ax.axvline(6.5, color=INK2, lw=1, ls="--"); ax.text(6.6, -0.75, "random order: 6.5%", fontsize=9, color=INK2, va="center")
ax.set_xlabel("Wrong-domain results in the top 10 (lower is better)"); ax.set_xlim(0, 21); ax.set_ylim(-1.2, len(rows) - 0.5)
ax.set_title("Using the extracted domain halves the mistake; the graph walk helps little", loc="left", fontsize=12, color=INK)
save(fig, "fig1_trap_rate.png")

# 2. Graph walk vs domain score when the domain is hidden
conds = ["Domain stated\nin the text", "Domain clues\npartly removed", "Domain clues\nheavily removed"]
series = [("Baseline", [14.1, 21.3, 21.7], GREY), ("+ graph walk", [12.1, 15.8, 18.6], ORANGE),
          ("+ domain score", [7.7, 12.6, 14.2], BLUE), ("+ domain score + walk", [7.7, 11.6, 15.4], AQUA)]
fig, ax = plt.subplots(figsize=(8.2, 4.2)); w = 0.2
for k, (name, vals, c) in enumerate(series):
    xs = [i + (k - 1.5) * w for i in range(3)]
    ax.bar(xs, vals, width=w - 0.02, color=c, label=name)
    for x, v in zip(xs, vals): ax.text(x, v + 0.3, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(conds); ax.set_ylabel("Wrong-domain results in top 10 (%)")
ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.02), fontsize=9.5); ax.set_ylim(0, 25)
ax.set_title("Even when the domain is hidden, the walk does not beat a direct domain score", loc="left", fontsize=12, color=INK, pad=24)
save(fig, "fig2_graph_vs_domain.png")

# 3. Why the graph is weak: shared nodes
types = ["Sector", "Domain", "Function", "Technique", "Entity"]
true_ = [33.6, 9.0, 3.0, 21.0, 4.4]; trap = [1.1, 0.0, 0.9, 21.9, 0.8]
fig, ax = plt.subplots(figsize=(8.2, 3.8)); w = 0.36
ax.bar([i - w / 2 for i in range(5)], true_, w - 0.03, color=BLUE, label="true matches")
ax.bar([i + w / 2 for i in range(5)], trap, w - 0.03, color=ORANGE, label="wrong-domain pairs")
for i in range(5):
    ax.text(i - w / 2, true_[i] + 0.6, f"{true_[i]:.1f}", ha="center", fontsize=9); ax.text(i + w / 2, trap[i] + 0.6, f"{trap[i]:.1f}", ha="center", fontsize=9)
ax.set_xticks(range(5)); ax.set_xticklabels(types); ax.set_ylabel("Pairs sharing a node of this type (%)")
ax.legend(frameon=False, loc="upper right"); ax.set_ylim(0, 40)
ax.set_title("Few pairs share a node, and shared techniques link wrong pairs just as often", loc="left", fontsize=12, color=INK)
save(fig, "fig3_shared_nodes.png")

# 4. Where the technology term is lost in project documents
steps = ["Full document", "3 chunks retrieved\nby RAG", "LLM summary\nof the chunks", "Evidence form from\nthe full document*"]
vals = [100, 12.5, 10.2, 97.7]; cols = [GREY, ORANGE, ORANGE, BLUE]
fig, ax = plt.subplots(figsize=(8.2, 3.9))
ax.bar(range(4), vals, color=cols, width=0.58)
for i, v in enumerate(vals): ax.text(i, v + 1.5, f"{v:g}%", ha="center", fontsize=10.5)
ax.set_xticks(range(4)); ax.set_xticklabels(steps); ax.set_ylim(0, 112)
ax.set_ylabel("Documents where the technology\n(e.g. .NET, C#) is still present")
ax.set_title("In the current pipeline the technology disappears at the retrieval step", loc="left", fontsize=12, color=INK)
fig.text(0.01, -0.04, "* true technology family among the families the form lists; 128 documents that name their technology", fontsize=8.5, color=INK2)
save(fig, "fig4_term_loss.png")
print("ok")
