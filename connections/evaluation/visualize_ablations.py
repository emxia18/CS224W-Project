"""Figures that show how much each part of the model matters (validation only).

Controlled comparisons: each panel changes one thing and keeps the rest fixed.
Per-seed numbers come from the run folders in runs/ where they exist, otherwise
from the tables in results/*.md (cited next to each constant). Writes to figures/:

  ablation_overview.png          four panels: training objective, message passing,
                                 decoder, and features added on top of the model
  ablation_sources_by_type.png   which similarity source recovers which kind of group
  ablation_mp_paired.png         message passing, puzzle by puzzle (5-seed means)
  ablation_mp_example.png        one puzzle with and without message passing (5-seed ensembles)
  ablation_decoding_example.png  one puzzle decoded greedily vs exactly (final model)
  ablation_edges_ladder.png      one puzzle across the model ladder: learned edge weights and
                                 GATv2 attention after each added source (5-seed averages)
  ablation_edges_summary.png     the same two measures over all validation puzzles

  python -m connections.evaluation.visualize_ablations
"""

import argparse
import json
import os
from pathlib import Path

from connections.evaluation.visualize_model import (  # also configures matplotlib
    BLUE, GRID, GROUP_COLORS, GROUP_MARKERS, INK, INK_2, MUTED, ROOT, draw_board, draw_graph,
    gold_groups, plt, run_with_internals)
import numpy as np
import torch

from connections.evaluation.ensemble_runs import load_model, load_split, score
from connections.model.decoding import QUARTETS, decode, decode_greedy

RUNS = ROOT / "runs"
FINAL = [RUNS / f"next/wordplay_wiki_seed{s}" for s in range(5)]
WITH_MP = [RUNS / f"residual_crf_sim/ft_wn_nb_pc_seed{s}" for s in range(5)]
NO_MP = [RUNS / f"next/nomp_seed{s}" for s in range(5)]
ADDITIONS = [  # (label, runs) for the "features on top" panel
    ("fastText + WordNet\n+ Numberbatch", [RUNS / f"residual_crf_sim/ft_wn_nb_seed{s}" for s in range(5)]),
    ("+ phrase completion\n(Numberbatch)", WITH_MP),
    ("+ wordplay features", [RUNS / f"next/wordplay_seed{s}" for s in range(5)]),
    ("+ Wikipedia phrases\n(final model)", FINAL),
    ("+ ConceptNet", [RUNS / f"next/thematic_cn_seed{s}" for s in range(5)]),
    ("+ concept nodes\n(heterogeneous graph)", [RUNS / f"hetero/concepts3_seed{s}" for s in range(5)]),
]
# results/residual_crf_embeddings.md, MPNet: per-seed validation groups.
MPNET_OBJECTIVES = [("BCE loss", [49, 48, 45, 44, 42]), ("CRF loss", [50, 52, 61, 42, 52]),
                    ("Residual + BCE", [54, 62, 60, 58, 60]), ("Residual + CRF", [58, 57, 58, 66, 60])]
MPNET_COSINE = 55
# results/residual_crf_embeddings.md, fastText.
FASTTEXT_OBJECTIVES = [("BCE loss\n(original GNN)", [79, 95, 80, 70, 84]),
                       ("Residual + CRF", [112, 119, 115, 120, 118])]
FASTTEXT_COSINE = 106
# results/final_model.md: greedy decoding of the five final checkpoints.
FINAL_GREEDY = [126, 131, 128, 127, 111]
# results/similarity_sources.md: groups recovered by type, untrained weighted sum.
GROUP_TYPES = [("Synonym", 126), ("Thematic", 193), ("Phrase\ncompletion", 41), ("Spelling", 19), ("Sound", 13)]
TYPE_ROWS = [("fastText only", [56, 41, 4, 1, 4], MUTED),
             ("+ WordNet senses + Numberbatch", [65, 50, 6, 3, 4], "#8fb8ee"),
             ("+ phrase completion", [67, 53, 12, 3, 4], BLUE)]


def groups_of(run):
    """Validation groups recovered by a run (from its recorded metrics)."""
    return round(98 * json.loads((run / "metrics.json").read_text())["mean_correct_groups"])


def per_puzzle(run):
    return np.array(json.loads((run / "metrics.json").read_text())["correct_per_puzzle"])


def dot_panel(ax, rows, title, reference=None, reference_label=None, highlight=None):
    """One row per variant: five seed dots and a mean bar. Higher is better."""
    for y, (label, values) in enumerate(rows):
        values = np.asarray(values, dtype=float)
        mean = values.mean()
        color = BLUE if highlight is None or y in highlight else INK_2
        ax.scatter(values, np.full(len(values), y) + np.linspace(-0.12, 0.12, len(values)),
                   s=22, color=MUTED, zorder=2, edgecolor="white", lw=0.6)
        ax.plot([mean, mean], [y - 0.3, y + 0.3], color=color, lw=3, solid_capstyle="round", zorder=3)
        ax.text(mean, y - 0.34, f"{mean:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK,
                fontweight="bold")
    if reference is not None:
        ax.axvline(reference, color=INK_2, lw=1, ls="--", zorder=1)
        ax.text(reference, -0.55, f" {reference_label}", fontsize=8, color=INK_2, va="top")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(-0.75, len(rows) - 0.4)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Validation groups recovered (of 392)")
    ax.set_title(title, loc="left", fontsize=10)


def plot_overview(path):
    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 6, hspace=0.45, wspace=1.1)
    a1, a2, b = fig.add_subplot(grid[0, 0:2]), fig.add_subplot(grid[0, 2:4]), fig.add_subplot(grid[0, 4:6])
    c, d = fig.add_subplot(grid[1, 0:2]), fig.add_subplot(grid[1, 3:6])
    dot_panel(a1, MPNET_OBJECTIVES, "A. Training objective, MPNet vectors\n"
              "the residual scorer is what beats cosine", MPNET_COSINE, "untrained cosine", highlight={3})
    dot_panel(a2, FASTTEXT_OBJECTIVES, "A. Training objective, fastText vectors\n"
              "the original BCE GNN is worse than no training", FASTTEXT_COSINE, "untrained cosine",
              highlight={1})
    diff = np.mean([per_puzzle(r) for r in WITH_MP], 0) - np.mean([per_puzzle(r) for r in NO_MP], 0)
    dot_panel(b, [("No message passing\n(self-loops only)", [groups_of(r) for r in NO_MP]),
                  ("GATv2 message\npassing", [groups_of(r) for r in WITH_MP])],
              f"B. Message passing (strong features)\n+{diff.sum():.1f} groups, 95% CI [+0.4, +12.8]",
              highlight={1})
    dot_panel(c, [("Greedy: best quartet,\nthen repeat", FINAL_GREEDY),
                  ("Exact: best of 2.6M\npartitions", [groups_of(r) for r in FINAL])],
              "C. Decoder (final model, same scores)\nexact decoding is worth ~60 groups", highlight={1})
    dot_panel(d, [(label, [groups_of(r) for r in runs]) for label, runs in ADDITIONS],
              "D. Knowledge sources added to the trained model (each row: 5 new training runs)",
              highlight={3, 5})
    for ax in (a1, a2, b, c, d):
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 3, hi + 3)
    fig.suptitle("What each part of the model is worth (validation; gray dots = 5 seeds, bar = mean)",
                 x=0.06, ha="left", fontweight="bold", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_sources_by_type(path):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(GROUP_TYPES))
    w = 0.26
    for k, (label, values, color) in enumerate(TYPE_ROWS):
        share = [v / total for v, (_, total) in zip(values, GROUP_TYPES)]
        bars = ax.bar(x + (k - 1) * (w + 0.02), share, w, color=color, label=label)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, str(v),
                    ha="center", fontsize=7.5, color=INK_2)
    ax.set_xticks(x, [f"{name}\n({total} groups)" for name, total in GROUP_TYPES], fontsize=9)
    ax.set_ylabel("Share of groups recovered")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Each similarity source fixes a different kind of group (untrained scores, "
                 "numbers = groups)\nphrase completion triples recovered fill-in-the-blank groups; "
                 "spelling and sound groups stay hard", loc="left", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def plot_mp_paired(path):
    diff = np.mean([per_puzzle(r) for r in WITH_MP], 0) - np.mean([per_puzzle(r) for r in NO_MP], 0)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    order = np.argsort(diff)
    colors = [BLUE if d > 0 else (MUTED if d == 0 else "#ec4647") for d in diff[order]]
    ax.bar(np.arange(len(diff)), diff[order], color=colors, width=0.8)
    ax.axhline(0, color=INK_2, lw=0.8)
    better, worse = int((diff > 0).sum()), int((diff < 0).sum())
    ax.set_xticks([])
    ax.set_xlabel("98 validation puzzles, sorted")
    ax.set_ylabel("Groups gained per puzzle\n(mean of 5 seeds)")
    ax.set_title(f"Message passing, puzzle by puzzle: better on {better}, worse on {worse}, "
                 f"net +{diff.sum():.1f} groups", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.savefig(path)
    plt.close(fig)


def ensemble_scores(runs, vectors, mapping):
    models = [load_model(r, vectors.shape[1])[0] for r in runs]
    config = json.loads((runs[0] / "config.json").read_text())
    puzzles = load_split(config, "val", config.get("homophone_cache"), vectors, mapping)
    return np.mean(score(models, puzzles), axis=0), puzzles


def plot_mp_example(vectors, mapping, path, date=None):
    with_mp, puzzles = ensemble_scores(WITH_MP, vectors, mapping)
    no_mp, _ = ensemble_scores(NO_MP, vectors, mapping)
    found = lambda s, p: len(set(decode(s)) & p["positives"])
    rows = [(found(a, p) - found(b, p), found(a, p), i) for i, (a, b, p) in enumerate(zip(with_mp, no_mp, puzzles))]
    if date:
        index = next(i for i, p in enumerate(puzzles) if p["record"]["date"] == date)
    else:
        index = max(rows)[2]
    p = puzzles[index]
    words = p["record"]["words"]
    groups, label = gold_groups(p)
    gold = [set(g) for g in groups]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    draw_board(axes[0], words, label, groups, "Answer key",
               names=[a["answerDescription"].title() for a in p["record"]["answers"]])
    for ax, s, name in ((axes[1], no_mp[index], "No message passing"), (axes[2], with_mp[index], "With GATv2 message passing")):
        pred = [list(QUARTETS[q]) for q in decode(s)]
        draw_board(ax, words, label, pred, f"{name}: {sum(set(g) in gold for g in pred)}/4 groups", gold)
    fig.suptitle(f"Message passing on puzzle {p['record']['date']} (each model a 5-seed ensemble, "
                 "identical features and parameters)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return p["record"]["date"]


def plot_decoding_example(vectors, mapping, path, date=None):
    model, config = load_model(FINAL[1], vectors.shape[1])
    puzzles = load_split(config, "val", config.get("homophone_cache"), vectors, mapping)
    scores = score([model], puzzles)[0]
    found = lambda groups, p: len(set(groups) & p["positives"])
    if date:
        index = next(i for i, p in enumerate(puzzles) if p["record"]["date"] == date)
    else:
        index = max(range(len(puzzles)), key=lambda i: (
            found(decode(scores[i]), puzzles[i]) - found(decode_greedy(scores[i]), puzzles[i]),
            found(decode(scores[i]), puzzles[i])))
    p, s = puzzles[index], scores[index]
    words = p["record"]["words"]
    groups, label = gold_groups(p)
    gold = [set(g) for g in groups]
    rank = {q: r + 1 for r, q in enumerate(np.argsort(-s))}
    greedy, exact = decode_greedy(s), decode(s)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    draw_board(axes[0], words, label, groups, "Answer key",
               names=[a["answerDescription"].title() for a in p["record"]["answers"]])
    for ax, picks, name in ((axes[1], greedy, "Greedy (picked top to bottom)"), (axes[2], exact, "Exact")):
        draw_board(ax, words, label, [list(QUARTETS[q]) for q in picks],
                   f"{name}: {found(picks, p)}/4 groups, total score {s[picks].sum():.1f}", gold,
                   names=[f"quartet rank #{rank[q]} of 1,820, score {s[q]:.1f}" for q in picks])
    fig.suptitle(f"Decoding puzzle {p['record']['date']}, same model scores: greedy grabs the top quartet "
                 "and strands the rest; exact maximizes the total", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return p["record"]["date"]


LADDER = [  # one trained model per step; each step adds one thing to the step before
    ("fastText only", [RUNS / f"residual_crf/fasttext_seed{s}" for s in range(5)]),
    ("+ WordNet senses\n+ Numberbatch", [RUNS / f"residual_crf_sim/ft_wn_nb_seed{s}" for s in range(5)]),
    ("+ phrase completion\n(Numberbatch)", WITH_MP),
    ("+ wordplay features", [RUNS / f"next/wordplay_seed{s}" for s in range(5)]),
    ("+ Wikipedia phrases\n(final model)", FINAL),
    ("+ ConceptNet", [RUNS / f"next/thematic_cn_seed{s}" for s in range(5)]),
]


def edge_weights(model, puzzle):
    """The model's own pair weight: a * cosine + sum_k b_k * similarity_k (its baseline score per pair)."""
    x = puzzle["x"].numpy()
    weights = model.residual_scale.item() * (x @ x.T)
    if model.extra_similarities:
        scales = model.similarity_scales.detach().numpy()
        weights = weights + np.tensordot(scales, puzzle["similarities"].numpy(), axes=1)
    return weights


def ladder_step(runs, vectors, mapping):
    """For one step: per puzzle, seed-averaged edge weights, attention and ensemble scores."""
    models = [load_model(r, vectors.shape[1])[0] for r in runs]
    config = json.loads((runs[0] / "config.json").read_text())
    puzzles = load_split(config, "val", config.get("homophone_cache"), vectors, mapping)
    out = []
    for p in puzzles:
        internals = [run_with_internals(m, p) for m in models]
        out.append({
            "edges": np.mean([edge_weights(m, p) for m in models], 0),
            "attention": np.mean([i[1] for i in internals], 0),
            "scores": np.mean([i[0] for i in internals], 0),
        })
    return puzzles, out


SHORT_NAMES = ["fastText", "+ WordNet\n+ Numberbatch", "+ phrases\n(Numberbatch)", "+ wordplay",
               "+ Wikipedia\n(final)", "+ ConceptNet"]


def pair_auc(weights, label):
    """Chance that a same-group pair outweighs an other-group pair (symmetrized weights)."""
    sym = (weights + weights.T) / 2
    iu = np.triu_indices(16, 1)
    values, same = sym[iu], (label[:, None] == label[None, :])[iu]
    pos, neg = values[same], values[~same]
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


def top_within(weights, label, top=24):
    """How many of the `top` strongest symmetric links join two words of the same group."""
    sym = (weights + weights.T) / 2
    iu = np.triu_indices(16, 1)
    chosen = np.argsort(-sym[iu])[:top]
    return int((label[iu[0][chosen]] == label[iu[1][chosen]]).sum())


def same_group_attention(attention, label):
    """Share of a word's attention to other words that goes to its own group (chance 3/15)."""
    same = (label[:, None] == label[None, :]) & ~np.eye(16, dtype=bool)
    other = ~np.eye(16, dtype=bool)
    return attention[same].sum() / attention[other].sum()


def plot_edges_ladder(vectors, mapping, ladder_path, summary_path, date=None):
    steps = [(name, *ladder_step(runs, vectors, mapping)) for name, runs in LADDER]
    puzzles = steps[0][1]
    found = [[len(set(decode(r["scores"])) & p["positives"]) for r, p in zip(step[2], puzzles)]
             for step in steps]
    if date:
        index = next(i for i, p in enumerate(puzzles) if p["record"]["date"] == date)
    else:
        # A puzzle that improves over several steps and ends solved, with no drops.
        def climb(i):
            path = [f[i] for f in found]
            rises = sum(b > a for a, b in zip(path, path[1:]))
            drops = sum(b < a for a, b in zip(path, path[1:]))
            return (drops == 0, path[-1] == 4, rises, path[-1] - path[0])
        index = max(range(len(puzzles)), key=climb)
    p = puzzles[index]
    words = p["record"]["words"]
    _, label = gold_groups(p)

    fig, axes = plt.subplots(2, len(steps), figsize=(4.0 * len(steps), 9.4))
    for k, (name, _, results) in enumerate(steps):
        r = results[index]
        draw_graph(axes[0, k], words, label, r["edges"], f"{name}\n{found[k][index]}/4 groups solved",
                   fontsize=6.5, node_size=70)
        draw_graph(axes[1, k], words, label, r["attention"],
                   f"attention: {same_group_attention(r['attention'], label):.0%} to own group",
                   fontsize=6.5, node_size=70)
    axes[0, 0].text(-1.9, 0, "Edges in\n(learned pair\nweights)", rotation=90, ha="center", va="center",
                    fontsize=10, fontweight="bold", color=INK_2)
    axes[1, 0].text(-1.9, 0, "GATv2\nattention", rotation=90, ha="center", va="center",
                    fontsize=10, fontweight="bold", color=INK_2)
    handles = [plt.Line2D([], [], marker=GROUP_MARKERS[g], color=GROUP_COLORS[g], ls="", ms=8,
                          label=a["answerDescription"].title()) for g, a in enumerate(p["record"]["answers"])]
    handles.append(plt.Line2D([], [], color=MUTED, lw=2, label="Link across groups"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"How the graph changes as each source is added, puzzle {p['record']['date']}  "
                 "(24 strongest links per panel; each column a separately trained model, 5-seed average)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(ladder_path)
    plt.close(fig)

    # Summary over all validation puzzles: three measures, three panels (different units).
    labels = [gold_groups(q)[1] for q in puzzles]
    edge_auc = [np.mean([pair_auc(r["edges"], l) for r, l in zip(step[2], labels)]) for step in steps]
    attention_same = [np.mean([same_group_attention(r["attention"], l) for r, l in zip(step[2], labels)])
                      for step in steps]
    solved = [sum(f) for f in found]
    x = np.arange(len(steps))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    panels = (
        (axes[0], edge_auc, "Edges in: same-group pair AUC", "{:.3f}", None,
         "Input edges get a little better at separating\ngroups as sources are added"),
        (axes[1], attention_same, "Attention to own group (of non-self)", "{:.1%}", (3 / 15, "chance: 20%"),
         "Attention stays near chance until ConceptNet"),
    )
    for ax, values, ylabel, fmt, ref, title in panels:
        ax.plot(x, values, color=BLUE, lw=2, marker="o", ms=6)
        for a, b in zip(x, values):
            ax.annotate(fmt.format(b), (a, b), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        if ref:
            ax.axhline(ref[0], color=INK_2, lw=1, ls="--")
            ax.text(0, ref[0], ref[1], fontsize=8, color=INK_2, va="top")
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        lo, hi = min(values + ([ref[0]] if ref else [])), max(values)
        ax.set_ylim(lo - (hi - lo) * 0.3, hi + (hi - lo) * 0.35)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10)
    ax = axes[2]
    ax.bar(x, solved, color=BLUE, width=0.6)
    for a, b in zip(x, solved):
        ax.text(a, b + 3, str(b), ha="center", fontsize=8.5)
    ax.set_ylabel("Validation groups (of 392)")
    ax.set_title("Groups recovered (5-seed ensemble)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xticks(x, SHORT_NAMES, fontsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Across all 98 validation puzzles: small shifts in the edges, large gains in groups solved",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(summary_path)
    plt.close(fig)
    names = SHORT_NAMES
    edges_within = edge_auc
    print("edge ladder:", [f"{n.splitlines()[0]}: edge AUC {e:.3f}, attention {a:.1%}, groups {g}"
                           for n, e, a, g in zip(names, edges_within, attention_same, solved)])
    return p["record"]["date"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--mp-date", help="Puzzle date for the message-passing example")
    parser.add_argument("--decoding-date", help="Puzzle date for the decoding example")
    parser.add_argument("--ladder-date", help="Puzzle date for the edge-ladder example")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)

    plot_overview(args.output / "ablation_overview.png")
    plot_sources_by_type(args.output / "ablation_sources_by_type.png")
    plot_mp_paired(args.output / "ablation_mp_paired.png")
    config = json.loads((FINAL[0] / "config.json").read_text())
    vectors = np.load(Path(config["embedding_dir"]) / "embeddings.npy", allow_pickle=False)
    mapping = json.loads((Path(config["embedding_dir"]) / "word_to_row.json").read_text())
    print("message-passing example:", plot_mp_example(vectors, mapping, args.output / "ablation_mp_example.png",
                                                      args.mp_date))
    print("decoding example:", plot_decoding_example(vectors, mapping,
                                                     args.output / "ablation_decoding_example.png",
                                                     args.decoding_date))
    print("edge-ladder example:", plot_edges_ladder(vectors, mapping, args.output / "ablation_edges_ladder.png",
                                                    args.output / "ablation_edges_summary.png", args.ladder_date))
    print(f"Saved figures to {args.output}")


if __name__ == "__main__":
    main()
