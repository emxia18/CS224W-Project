"""Figures that show what the final model does, on validation puzzles.

Loads one frozen final-model checkpoint (default: runs/next/wordplay_wiki_seed1)
and writes PNGs to figures/:

  pipeline.png                 the model as a diagram
  training_curves.png          validation groups per epoch, five seeds
  progress.png                 groups recovered per development round (README table)
  attention_summary.png        where GATv2 attention goes, over all val puzzles
  node_separation.png          same-group vs other-group similarity of word states,
                               before and after message passing, over all val puzzles
  puzzle_<date>_sources.png    the five word-similarity matrices for one puzzle
  puzzle_<date>_attention.png  input similarity graph vs learned GATv2 attention
  puzzle_<date>_scores.png     all 1,820 quartet scores, untrained vs trained
  puzzle_<date>_solution.png   gold groups vs untrained and trained answers

Validation only: the test split is spent.

  python -m connections.evaluation.visualize_model
  python -m connections.evaluation.visualize_model --dates 2024/09/10 2024/10/02
"""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs/.matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import torch

from connections.evaluation.baselines import cosine_sum_scores
from connections.evaluation.ensemble_runs import load_model, load_split
from connections.model.decoding import QUARTETS, decode
from connections.model.gnn import quartet_pair_sum

# Four group colors (violet, yellow, aqua, red): passes the all-pairs colorblind and
# normal-vision checks. Each group also gets its own marker shape.
GROUP_COLORS = ["#6a4ce2", "#f2a600", "#00b894", "#ec4647"]
GROUP_MARKERS = ["o", "s", "^", "D"]
INK, INK_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
BLUE, ORANGE = "#257de0", "#f47230"
SOURCE_NAMES = {"fasttext": "fastText cosine", "wn": "WordNet senses", "nb": "ConceptNet Numberbatch",
                "pc": "Phrases (Numberbatch)", "pw": "Phrases (Wikipedia)"}

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


# ---------------------------------------------------------------- model internals

def run_with_internals(model, puzzle):
    """Scores plus the GATv2 layer's input states, attention, and output word states."""
    captured = {}

    def gat_hook(module, args, output):
        if "alpha" in captured:   # the re-run below fires this hook again
            return
        h, edge_index, edge_attr = args
        captured["alpha"] = None
        _, (edges, alpha) = module(h, edge_index, edge_attr, return_attention_weights=True)
        captured["edges"], captured["alpha"] = edges.numpy(), alpha.squeeze(-1).numpy()
        captured["before"] = h.numpy()

    handles = [model.gat.register_forward_hook(gat_hook),
               model.norm.register_forward_hook(lambda m, a, out: captured.__setitem__("after", out.numpy()))]
    try:
        with torch.no_grad():
            scores = model(puzzle["x"], word_inputs=puzzle.get("word_inputs"),
                           similarities=puzzle.get("similarities")).numpy()
    finally:
        for handle in handles:
            handle.remove()
    attention = np.zeros((16, 16))
    source, target = captured["edges"]
    attention[target, source] = captured["alpha"]   # row i: how much word i attends to each word
    return scores, attention, captured["before"], captured["after"]


def untrained_scores(config, puzzle):
    """Epoch-0 score: the train-fitted weighted sum of all similarity sources."""
    weights = [config["initial_residual_scale"]] + list(config["initial_similarity_scales"].values())
    x = puzzle["x"].numpy().astype(np.float64)
    quartets = torch.tensor(QUARTETS)
    total = weights[0] * cosine_sum_scores(x)
    for w, matrix in zip(weights[1:], puzzle["similarities"]):
        total = total + w * quartet_pair_sum(matrix, quartets).numpy()
    return total


def source_matrices(config, puzzle):
    """Name -> 16x16 similarity for fastText and each --similarity source."""
    x = puzzle["x"].numpy()
    names = ["fasttext"] + [item.split("=")[0] for item in config["similarity"]]
    return dict(zip(names, [x @ x.T] + list(puzzle["similarities"].numpy())))


def gold_groups(puzzle):
    """Gold groups as lists of word positions, plus a position -> group lookup."""
    words = puzzle["record"]["words"]
    groups = [[words.index(w) for w in answer["words"]] for answer in puzzle["record"]["answers"]]
    label = np.empty(16, dtype=int)
    for g, members in enumerate(groups):
        label[members] = g
    return groups, label


def cosine_matrix(z):
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    return z @ z.T


# ---------------------------------------------------------------- global figures

def box(ax, x, y, w, h, text, color, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="none"))
    ax.text(x + w / 2, y + h / 2 + (0.12 if sub else 0), text, ha="center", va="center",
            fontsize=10, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=8, color=INK_2)


def plot_pipeline(path):
    fig, ax = plt.subplots(figsize=(14, 3.2))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 3)
    ax.axis("off")
    steps = [
        ("16 words", "one node per word", "#eeeeee"),
        ("Word vectors", "fastText (300-d)", "#e3edfb"),
        ("Edge features", "cosine, WordNet, Numberbatch,\nphrases, wordplay", "#e3edfb"),
        ("GATv2 layer", "words attend to\nrelated words", "#ede9fc"),
        ("Score 1,820 quartets", "cosine-sum baseline\n+ learned correction", "#fdf1d6"),
        ("Exact decoding", "best 4 disjoint groups\n(of 2.6M partitions)", "#d9f4ee"),
    ]
    width, gap = 1.95, 0.42
    for i, (title, sub, color) in enumerate(steps):
        x = 0.1 + i * (width + gap)
        box(ax, x, 0.9, width, 1.3, title, color, sub)
        if i:
            ax.annotate("", xy=(x - 0.04, 1.55), xytext=(x - gap + 0.04, 1.55),
                        arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.5))
    ax.text(0.1, 2.65, "Final model: GATv2 + residual scorer + CRF loss", fontsize=12, fontweight="bold")
    ax.text(0.1, 0.35, "Trained end to end with a CRF loss over whole partitions; only the GATv2 layer, "
            "the quartet readout and the source weights are learned (134,534 parameters).",
            fontsize=9, color=INK_2)
    fig.savefig(path)
    plt.close(fig)


def plot_training_curves(runs, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    curves = []
    for run in runs:
        initial = json.loads((run / "initial_metrics.json").read_text())["mean_correct_groups"]
        history = json.loads((run / "history.json").read_text())
        curve = [initial * 98] + [row["mean_correct_groups"] * 98 for row in history]
        curves.append(curve)
        ax.plot(range(len(curve)), curve, color=MUTED, lw=1, zorder=1)
    mean = np.mean(curves, axis=0)
    ax.plot(range(len(mean)), mean, color=BLUE, lw=2, marker="o", ms=5, zorder=3, label="Mean of 5 seeds")
    ax.plot([], [], color=MUTED, lw=1, label="Individual seeds")
    best = int(np.argmax(mean))
    ax.annotate(f"{mean[best]:.1f}", (best, mean[best]), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=9, color=INK)
    ax.annotate(f"untrained: {mean[0]:.0f}", (0, mean[0]), textcoords="offset points", xytext=(6, -12),
                fontsize=9, color=INK_2)
    ax.set_xlabel("Epoch (0 = untrained)")
    ax.set_ylabel("Validation groups recovered (of 392)")
    ax.set_title("Training: gains come in the first 3–4 epochs, then overfitting", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def plot_progress(path):
    # From the README "Where things stand" table (validation, mean of 5 seeds).
    rows = [("MPNet", 55, 59.8), ("fastText", 106, 116.8), ("+ WordNet\n+ Numberbatch", 128, 150.6),
            ("+ phrase\ncompletion", 139, 174.0), ("+ Wikipedia\n+ wordplay (final)", 153, 184.6),
            ("+ ConceptNet", 148, 190.2), ("+ concept\nnodes", 148, 198.2)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(rows))
    w = 0.36
    base = ax.bar(x - w / 2 - 0.01, [r[1] for r in rows], w, color=MUTED, label="Untrained similarity")
    trained = ax.bar(x + w / 2 + 0.01, [r[2] for r in rows], w, color=BLUE, label="Trained GNN")
    for bar in trained:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3, f"{bar.get_height():.0f}",
                ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=8.5)
    ax.set_ylabel("Validation groups (of 392)")
    ax.set_title("Better word similarity is the biggest lever; training adds on top", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def plot_node_separation(model, puzzles, path):
    """Per puzzle: AUC that a same-group pair has higher cosine than an other-group pair.

    Scale-free, because the GATv2 output (after LayerNorm) compresses all cosines.
    """
    before, after = [], []
    for puzzle in puzzles:
        _, _, h_in, h_out = run_with_internals(model, puzzle)
        _, label = gold_groups(puzzle)
        iu = np.triu_indices(16, 1)
        same = (label[:, None] == label[None, :])[iu]
        for z, out in ((h_in, before), (h_out, after)):
            c = cosine_matrix(z)[iu]
            pos, neg = c[same], c[~same]
            out.append(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))
    before, after = np.array(before), np.array(after)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(before, after, s=28, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
    lim = [min(before.min(), after.min()) - 0.03, 1.0]
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--", zorder=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Before GATv2: AUC of same-group pairs")
    ax.set_ylabel("After GATv2: AUC of same-group pairs")
    above = int((after > before).sum())
    ax.axhline(0.5, color=GRID, lw=1, zorder=0)
    ax.set_title(f"Do group-mates get closer? Mean AUC {before.mean():.3f} before, {after.mean():.3f} after\n"
                 f"{above} of {len(before)} validation puzzles improve (above the dashed line)",
                 loc="left", fontsize=10)
    ax.grid(color=GRID, lw=0.8)
    fig.savefig(path)
    plt.close(fig)
    return before.mean(), after.mean(), above


def attention_stats(model, puzzles):
    """Per puzzle: share of attention on self, same-group words, other-group words."""
    rows = []
    for puzzle in puzzles:
        attention = run_with_internals(model, puzzle)[1]
        _, label = gold_groups(puzzle)
        same = (label[:, None] == label[None, :]) & ~np.eye(16, dtype=bool)
        rows.append((np.diag(attention).mean(), attention[same].sum() / 16,
                     attention[~same & ~np.eye(16, dtype=bool)].sum() / 16))
    return np.array(rows)


def plot_attention_summary(stats, path):
    """Observed attention split vs what uniform attention would give."""
    fig, ax = plt.subplots(figsize=(8, 2.6))
    parts = [("Itself", 1 / 16), ("Its own group (3 words)", 3 / 16), ("Other groups (12 words)", 12 / 16)]
    colors = [BLUE, "#00b894", MUTED]
    for row, values in ((1, stats.mean(0)), (0, [p[1] for p in parts])):
        left = 0
        for (name, _), v, c in zip(parts, values, colors):
            ax.barh(row, v - 0.004, left=left, color=c, height=0.6)
            if v > 0.05:
                ax.text(left + v / 2, row, f"{v:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if c != MUTED else INK, fontweight="bold")
            left += v
    ax.set_yticks([1, 0], ["GATv2 attention\n(98 val puzzles)", "Uniform attention"])
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=name) for (name, _), c in zip(parts, colors)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False)
    share = stats[:, 1].sum() / (stats[:, 1] + stats[:, 2]).sum()
    ax.set_title("Where each word's attention goes: 3x more to itself than uniform; among other words,\n"
                 f"its own group gets {share:.1%} (chance: 20%). Attention is not a group detector.",
                 loc="left", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- per-puzzle figures

def order_by_group(puzzle):
    groups, label = gold_groups(puzzle)
    order = [i for members in groups for i in members]
    return order, label


def plot_sources(config, puzzle, path):
    words = puzzle["record"]["words"]
    order, label = order_by_group(puzzle)
    mats = source_matrices(config, puzzle)
    fig, axes = plt.subplots(1, len(mats), figsize=(4.1 * len(mats), 4.6))
    for ax, (name, m) in zip(axes, mats.items()):
        m = m.copy()
        np.fill_diagonal(m, np.nan)
        m = m[np.ix_(order, order)]
        vmax = np.nanmax(np.abs(m)) or 1
        ax.imshow(m, cmap="Blues", vmin=0, vmax=vmax)
        for g in range(4):
            ax.add_patch(Rectangle((4 * g - 0.5, 4 * g - 0.5), 4, 4, fill=False, ec=GROUP_COLORS[g], lw=2.2))
        ax.set_xticks(range(16), [words[i] for i in order], rotation=90, fontsize=7)
        ax.set_yticks(range(16), [words[i] for i in order], fontsize=7)
        for tick, i in zip(ax.get_yticklabels(), order):
            tick.set_color(INK)
        ax.set_title(SOURCE_NAMES.get(name, name), loc="left", fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(f"Five views of word similarity, {puzzle['record']['date']}: darker = more similar; "
                 "colored boxes are the true groups", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def circle_layout(label):
    """Words placed on a circle in four arcs, one per true group."""
    pos = np.zeros((16, 2))
    for g in range(4):
        members = np.where(label == g)[0]
        for k, i in enumerate(members):
            angle = np.pi / 2 - 2 * np.pi * (g * 4 + k + 0.5 * g) / 18
            pos[i] = np.cos(angle), np.sin(angle)
    return pos


def draw_graph(ax, words, label, weights, title, top=24, color=INK_2, fontsize=8, node_size=150):
    pos = circle_layout(label)
    sym = (weights + weights.T) / 2
    np.fill_diagonal(sym, -np.inf)
    iu = np.triu_indices(16, 1)
    chosen = np.argsort(-sym[iu])[:top]
    values = sym[iu][chosen]
    lo, hi = values.min(), values.max()
    same = 0
    for idx, v in zip(chosen, values):
        i, j = iu[0][idx], iu[1][idx]
        strength = (v - lo) / (hi - lo + 1e-9)
        within = label[i] == label[j]
        same += within
        ax.plot(*zip(pos[i], pos[j]), color=GROUP_COLORS[label[i]] if within else MUTED,
                lw=0.8 + 3.2 * strength, alpha=0.35 + 0.6 * strength, zorder=1,
                solid_capstyle="round")
    for i in range(16):
        ax.scatter(*pos[i], s=node_size, color=GROUP_COLORS[label[i]], marker=GROUP_MARKERS[label[i]],
                   edgecolor="white", lw=2, zorder=3)
        ax.text(*(pos[i] * 1.2), words[i], ha="center", va="center", fontsize=fontsize, color=INK, zorder=4)
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{title}\n{same} of {top} strongest links are within a true group", loc="left",
                 fontsize=max(fontsize + 2, 8))
    return same


def plot_attention(config, puzzle, attention, path, same_share=None):
    words = puzzle["record"]["words"]
    _, label = gold_groups(puzzle)
    mats = source_matrices(config, puzzle)
    weights = [config["initial_residual_scale"]] + list(config["initial_similarity_scales"].values())
    combined = sum(w * m for w, m in zip(weights, mats.values()))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4))
    draw_graph(axes[0], words, label, combined, "Input: weighted sum of similarity sources")
    draw_graph(axes[1], words, label, attention, "Learned: GATv2 attention between words")
    handles = [plt.Line2D([], [], marker=GROUP_MARKERS[g], color=GROUP_COLORS[g], ls="", ms=8,
                          label=a["answerDescription"].title())
               for g, a in enumerate(puzzle["record"]["answers"])]
    handles.append(plt.Line2D([], [], color=MUTED, lw=2, label="Link across groups"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"Who each word listens to, {puzzle['record']['date']} (24 strongest links shown)",
                 x=0.01, ha="left", fontweight="bold")
    if same_share is not None:
        fig.text(0.01, 0.905, "Attention links words with related meanings or shared phrases, not only "
                 f"group-mates: over all validation puzzles, {same_share:.0%} of a word's attention to "
                 "other words goes to its own group (chance: 20%).", fontsize=9, color=INK_2)
    fig.savefig(path)
    plt.close(fig)


def plot_scores(puzzle, untrained, trained, path):
    positives = puzzle["positives"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for ax, scores, title in ((axes[0], untrained, "Untrained (similarity sum)"),
                              (axes[1], trained, "Trained GNN")):
        order = np.argsort(-scores)
        ranks = {q: r + 1 for r, q in enumerate(order)}
        ax.plot(np.arange(1, 1821), scores[order], color=MUTED, lw=1.5, zorder=1)
        chosen = set(decode(scores))
        for q in positives:
            g = next(g for g, a in enumerate(puzzle["record"]["answers"])
                     if set(QUARTETS[q]) == {puzzle["record"]["words"].index(w) for w in a["words"]})
            hit = q in chosen
            ax.scatter(ranks[q], scores[q], s=70, color=GROUP_COLORS[g], marker=GROUP_MARKERS[g],
                       edgecolor=INK if hit else "white", lw=1.5, zorder=3)
            ax.annotate(f"#{ranks[q]}", (ranks[q], scores[q]), textcoords="offset points",
                        xytext=(7, 10 if g % 2 else -12),
                        fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.set_xlabel("Quartet rank (log scale, of 1,820)")
        ax.set_ylabel("Score")
        found = len(chosen & positives)
        ax.set_title(f"{title}: {found}/4 groups found", loc="left", fontsize=10)
        ax.grid(color=GRID, lw=0.8)
    handles = [plt.Line2D([], [], marker=GROUP_MARKERS[g], color=GROUP_COLORS[g], ls="", ms=8,
                          label=a["answerDescription"].title())
               for g, a in enumerate(puzzle["record"]["answers"])]
    handles.append(plt.Line2D([], [], marker="o", color="white", markeredgecolor=INK, ls="", ms=8,
                              label="Dark outline: picked by the decoder"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"Where the true groups rank among all 1,820 quartets, {puzzle['record']['date']}",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def draw_board(ax, words, label, groups, title, gold=None, names=None):
    """Rows of four word tiles; tile color = the word's true group."""
    ax.set_xlim(0, 4.3)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10)
    for r, members in enumerate(groups):
        y = 3.85 - r * 1.25
        if names:
            ax.text(0.06, y + 0.94, names[r], fontsize=8, color=INK_2, va="bottom")
        correct = gold is not None and set(members) in gold
        for c, i in enumerate(members):
            ax.add_patch(FancyBboxPatch((c + 0.04, y), 0.92, 0.88, boxstyle="round,pad=0,rounding_size=0.08",
                                        facecolor=GROUP_COLORS[label[i]], edgecolor="none", alpha=0.9))
            text = words[i] if len(words[i]) <= 11 else words[i][:10] + "…"
            ax.text(c + 0.5, y + 0.44, text, ha="center", va="center", fontsize=7.5,
                    fontweight="bold", color=INK)
        if gold is not None:
            ax.text(4.08, y + 0.44, "✓" if correct else "✗", fontsize=13, va="center",
                    color="#008a17" if correct else INK_2)


def plot_solution(puzzle, untrained, trained, path):
    words = puzzle["record"]["words"]
    groups, label = gold_groups(puzzle)
    gold = [set(g) for g in groups]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    draw_board(axes[0], words, label, groups, "Answer key",
               names=[a["answerDescription"].title() for a in puzzle["record"]["answers"]])
    for ax, scores, name in ((axes[1], untrained, "Untrained similarity"), (axes[2], trained, "Trained GNN")):
        pred = [list(QUARTETS[q]) for q in decode(scores)]
        found = sum(set(p) in gold for p in pred)
        draw_board(ax, words, label, pred, f"{name}: {found}/4 groups", gold)
    fig.suptitle(f"Puzzle {puzzle['record']['date']}: each row is one predicted group; "
                 "tile color shows the word's true group", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/next/wordplay_wiki_seed1")
    parser.add_argument("--seed-runs", type=Path, nargs="+",
                        default=[ROOT / f"runs/next/wordplay_wiki_seed{s}" for s in range(5)])
    parser.add_argument("--dates", nargs="*", help="Validation puzzle dates (YYYY/MM/DD) to draw; "
                        "default picks puzzles the trained model fixes")
    parser.add_argument("--count", type=int, default=3, help="Puzzles to draw when --dates is not given")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)   # configs use paths relative to the repository

    vectors = np.load(Path(json.loads((args.run / "config.json").read_text())["embedding_dir"])
                      / "embeddings.npy", allow_pickle=False)
    model, config = load_model(args.run, vectors.shape[1])
    mapping = json.loads((Path(config["embedding_dir"]) / "word_to_row.json").read_text())
    puzzles = load_split(config, "val", config.get("homophone_cache"), vectors, mapping)

    plot_pipeline(args.output / "pipeline.png")
    plot_training_curves(args.seed_runs, args.output / "training_curves.png")
    plot_progress(args.output / "progress.png")
    b, a, above = plot_node_separation(model, puzzles, args.output / "node_separation.png")
    print(f"node separation AUC: before {b:.3f}, after {a:.3f}, {above}/{len(puzzles)} puzzles improve")
    stats = attention_stats(model, puzzles)
    plot_attention_summary(stats, args.output / "attention_summary.png")
    same_share = stats[:, 1].sum() / (stats[:, 1] + stats[:, 2]).sum()
    print(f"attention: self {stats[:, 0].mean():.1%}, same group {stats[:, 1].mean():.1%}, "
          f"other groups {stats[:, 2].mean():.1%}; same-group share of non-self {same_share:.1%}")

    results = []
    for p in puzzles:
        trained = run_with_internals(model, p)[0]
        base = untrained_scores(config, p)
        results.append((len(set(decode(trained)) & p["positives"]),
                        len(set(decode(base)) & p["positives"]), p))
    total_t = sum(r[0] for r in results)
    total_u = sum(r[1] for r in results)
    print(f"validation groups: trained {total_t}, untrained {total_u}")

    if args.dates:
        chosen = [p for p in puzzles if p["record"]["date"] in set(args.dates)]
    else:
        # Biggest improvements first; prefer puzzles the trained model solves fully.
        ranked = sorted(results, key=lambda r: (r[0] - r[1], r[0]), reverse=True)
        chosen = [r[2] for r in ranked[:args.count]]
    for p in chosen:
        stem = "puzzle_" + p["record"]["date"].replace("/", "-")
        trained, attention, before, after = run_with_internals(model, p)
        base = untrained_scores(config, p)
        plot_sources(config, p, args.output / f"{stem}_sources.png")
        plot_attention(config, p, attention, args.output / f"{stem}_attention.png", same_share)
        plot_scores(p, base, trained, args.output / f"{stem}_scores.png")
        plot_solution(p, base, trained, args.output / f"{stem}_solution.png")
        print(f"{stem}: untrained {len(set(decode(base)) & p['positives'])}/4, "
              f"trained {len(set(decode(trained)) & p['positives'])}/4")
    print(f"Saved figures to {args.output}")


if __name__ == "__main__":
    main()
