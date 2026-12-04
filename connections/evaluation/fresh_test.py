"""One-time evaluation of frozen models on the fresh test split (puzzles after 2025-03-24).

Each --group NAME=GLOB is one configuration (e.g. seeds 0-4) trained with
train_gnn.py or hetero/train_concepts.py. Their inputs are remapped to caches
that cover the fresh words (data/embeddings -> --cache-dir, data/processed ->
--data-dir, homophone cache -> CACHE_DIR/homophones-test), built by
connections.data.fresh_test and connections.data.overlay_caches. Concept-node
IDF values come from the training caches (ConceptSource idf_reference).

1. Every run must reproduce its recorded validation score with the remapped
   inputs (validation puzzles are unchanged, so this checks the remapping).
2. Every run is scored once on the fresh test split, with per-seed, seed-mean
   and 5-seed-ensemble results, two untrained references per configuration
   (embedding cosine, and the configuration's untrained weighted score), and
   paired bootstrap CIs over puzzles for every --compare A:B (seed-averaged).
3. Results by category type (rule-based tags from analyze_failures) and by the
   group's position in the archive's list (yellow, green, blue, purple).

Refuses to overwrite --output: the fresh split is meant to be evaluated once.

  python -m connections.evaluation.fresh_test --confirm-fresh-test \\
    --group final='runs/next/wordplay_wiki_seed*' --group concepts='runs/hetero/concepts3_seed*' \\
    --compare concepts:final --output runs/fresh/results.json
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from connections.evaluation.analyze_failures import TYPES, category_type
from connections.evaluation.baselines import cosine_sum_scores
from connections.evaluation.ensemble_runs import bootstrap, load_model, load_split
from connections.hetero.concepts import feature_dim, parse_sources, puzzle_concepts
from connections.hetero.model import ConceptQuartetGNN
from connections.model.decoding import QUARTET_IDS, QUARTETS, decode
from connections.model.gnn import QuartetGNN, quartet_pair_sum
from connections.paths import ROOT

COLORS = ("yellow", "green", "blue", "purple")
MERGED_TYPES = ("Semantic or thematic",) + TYPES[2:]  # synonyms are annotated for validation only


def remap_path(value, cache_dir):
    """data/embeddings/X (relative or absolute) -> cache_dir/X; other paths unchanged."""
    text = str(value)
    for prefix in (str(ROOT / "data/embeddings") + "/", "data/embeddings/"):
        if text.startswith(prefix):
            return str(Path(cache_dir) / text[len(prefix):])
    return text


def remap_spec(spec, cache_dir):
    """NAME=KIND:DIR or NAME=DIR with DIR remapped."""
    name, _, rest = spec.partition("=")
    kind, sep, directory = rest.rpartition(":")
    return f"{name}={kind}{sep}{remap_path(directory, cache_dir)}"


def remap(config, cache_dir, data_dir):
    config = dict(config)
    config["embedding_dir"] = remap_path(config["embedding_dir"], cache_dir)
    config["similarity"] = [remap_spec(s, cache_dir) for s in config.get("similarity") or []]
    config["data_dir"] = str(data_dir)
    if config.get("concept"):
        config["concept_reference"] = {s.partition("=")[0]: s.partition("=")[2] for s in config["concept"]}
        config["concept"] = [remap_spec(s, cache_dir) for s in config["concept"]]
    return config


def load_concept_model(run, config, input_dim):
    """Rebuild a train_concepts.py run (ConceptQuartetGNN) from config.json and best.pt."""
    sources = len(config["concept"])
    base = QuartetGNN(config["hidden"], config["dropout"], pairwise_features=True,
                      orthographic_features=config["orthographic_features"],
                      homophone_features=config["homophone_features"], graph=config["graph"],
                      input_dim=input_dim, residual=True, extra_similarities=len(config["similarity"]))
    model = ConceptQuartetGNN(base, input_dim, max(sources, 1),
                              feature_dim(max(sources, 1), config["concept_min"], config["concept_max"]),
                              config["concept_hidden"], config["dropout"],
                              message_passing=not config.get("no_concept_message_passing", False))
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True)["model_state"])
    return model.eval()


def initial_weights(config):
    if "initial_weights" in config:
        return list(config["initial_weights"])
    return [config["initial_residual_scale"]] + list((config.get("initial_similarity_scales") or {}).values())


class Group:
    """One configuration: its runs, models and remapped inputs."""

    def __init__(self, name, pattern, cache_dir, data_dir):
        self.name = name
        self.runs = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.runs:
            raise ValueError(f"{name}: no runs match {pattern!r}")
        configs = [json.loads((run / "config.json").read_text()) for run in self.runs]
        keys = ("similarity", "concept", "concept_min", "concept_max", "embedding_dir", "homophone_features",
                "orthographic_features", "no_concept_message_passing")
        if any(c.get(k) != configs[0].get(k) for c in configs for k in keys):
            raise ValueError(f"{name}: runs use different inputs")
        self.original = configs[0]
        self.config = remap(configs[0], cache_dir, data_dir)
        self.homophone_cache = Path(cache_dir) / "homophones-test"
        self.concepts = bool(self.config.get("concept"))
        self.vectors = np.load(Path(self.config["embedding_dir"]) / "embeddings.npy", allow_pickle=False)
        self.mapping = json.loads((Path(self.config["embedding_dir"]) / "word_to_row.json").read_text())
        dim = self.vectors.shape[1]
        self.models = [load_concept_model(run, config, dim) if self.concepts else load_model(run, dim)[0]
                       for run, config in zip(self.runs, configs)]
        self.sources = (parse_sources(self.config["concept"], self.config["concept_reference"])
                        if self.concepts else None)

    def puzzles(self, split):
        puzzles = load_split(self.config, split, self.homophone_cache, self.vectors, self.mapping)
        if self.concepts:
            for puzzle in puzzles:
                graph = puzzle_concepts(puzzle["record"]["words"], self.sources,
                                        self.config["concept_min"], self.config["concept_max"])
                puzzle["word_inputs"] = dict(puzzle.get("word_inputs") or {}, concept_graph=graph)
        return puzzles

    @torch.no_grad()
    def scores(self, puzzles):
        return [np.stack([m(p["x"], word_inputs=p.get("word_inputs"), similarities=p.get("similarities")).numpy()
                          for p in puzzles]) for m in self.models]

    def untrained(self, puzzles):
        weights, quartets = initial_weights(self.original), torch.tensor(QUARTETS)
        return np.stack([weights[0] * cosine_sum_scores(p["x"].numpy().astype(np.float64))
                         + sum(w * quartet_pair_sum(m, quartets).numpy()
                               for w, m in zip(weights[1:], p.get("similarities", [])))
                         for p in puzzles])


def answer_ids(puzzle):
    """Quartet index of each answer group, in the archive's order."""
    position = {w: i for i, w in enumerate(puzzle["record"]["words"])}
    return [QUARTET_IDS[tuple(sorted(position[w] for w in answer["words"]))]
            for answer in puzzle["record"]["answers"]]


def recovered(scores, puzzles):
    """(puzzles, 4) 0/1: whether each answer group was recovered by exact decoding."""
    result = np.zeros((len(puzzles), 4), dtype=np.int64)
    for i, (s, p) in enumerate(zip(scores, puzzles)):
        chosen = set(decode(s))
        result[i] = [int(q in chosen) for q in answer_ids(p)]
    return result


def summary(hits):
    """hits: (puzzles, 4) 0/1, or a list of them (seeds) -> groups / solved, mean over seeds."""
    hits = np.asarray(hits if isinstance(hits, list) else [hits], dtype=float)
    groups = hits.sum((1, 2))
    solved = (hits.sum(2) == 4).sum(1)
    return {"groups": float(groups.mean()), "groups_std": float(groups.std(ddof=1)) if len(groups) > 1 else 0.0,
            "solved": float(solved.mean()), "per_seed_groups": groups.astype(int).tolist(),
            "per_seed_solved": solved.astype(int).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", action="append", required=True, metavar="NAME=GLOB")
    parser.add_argument("--compare", action="append", default=[], metavar="A:B",
                        help="Paired bootstrap of group A minus group B (or A minus B's untrained "
                             "references, B=NAME.untrained / NAME.cosine)")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/embeddings-fresh")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed_fresh")
    parser.add_argument("--split", default="test")
    parser.add_argument("--confirm-fresh-test", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} exists: the fresh test split is evaluated once")

    groups = []
    for item in args.group:
        name, _, pattern = item.partition("=")
        groups.append(Group(name, pattern, args.cache_dir, args.data_dir))

    # 1. Validation check with the remapped inputs.
    for group in groups:
        val = group.puzzles("val")
        for run, scores in zip(group.runs, group.scores(val)):
            got = int(recovered(scores, val).sum())
            recorded = round(len(val) * json.loads((run / "metrics.json").read_text())["mean_correct_groups"])
            print(f"{run}: val {got} groups (recorded {recorded}) {'OK' if got == recorded else 'MISMATCH'}",
                  flush=True)
            if got != recorded:
                parser.exit(1, "A model does not reproduce its recorded validation score; check inputs.\n")

    # 2. Fresh test, once.
    hits, results, puzzles_by_group = {}, {"split": str(args.data_dir / f"{args.split}.json"), "groups": {}}, {}
    for group in groups:
        puzzles = group.puzzles(args.split)
        puzzles_by_group[group.name] = puzzles
        per_seed = group.scores(puzzles)
        seeds = [recovered(s, puzzles) for s in per_seed]
        hits[group.name] = np.mean(seeds, axis=0)
        hits[group.name + ".ensemble"] = recovered(np.mean(per_seed, axis=0), puzzles)
        hits[group.name + ".untrained"] = recovered(group.untrained(puzzles), puzzles)
        hits[group.name + ".cosine"] = recovered(
            [cosine_sum_scores(p["x"].numpy().astype(np.float64)) for p in puzzles], puzzles)
        results["groups"][group.name] = {
            "runs": [str(r) for r in group.runs], "trained": summary(seeds),
            "ensemble": summary(hits[group.name + ".ensemble"]),
            "untrained": summary(hits[group.name + ".untrained"]),
            "cosine": summary(hits[group.name + ".cosine"]),
            "per_seed_hits": [s.tolist() for s in seeds],
            "ensemble_hits": hits[group.name + ".ensemble"].tolist(),
            "untrained_hits": hits[group.name + ".untrained"].tolist(),
        }
    first = puzzles_by_group[groups[0].name]
    n = len(first)
    results["puzzles"] = n
    results["dates"] = [p["record"]["date"] for p in first]

    print(f"\n### {results['split']}: {n} puzzles, {4 * n} groups\n")
    print("| Model | Groups | Accuracy | Solved | Per seed |\n|---|---:|---:|---:|---|")
    for group in groups:
        r = results["groups"][group.name]
        for label, key in (("embedding cosine, untrained", "cosine"), ("untrained weighted score", "untrained"),
                           ("trained, mean of seeds", "trained"), ("5-seed ensemble", "ensemble")):
            s = r[key]
            spread = f" ± {s['groups_std']:.1f}" if key == "trained" else ""
            print(f"| {group.name}: {label} | {s['groups']:.1f}{spread} | {s['groups'] / (4 * n):.1%} | "
                  f"{s['solved']:.1f} | {s['per_seed_groups'] if key == 'trained' else ''} |")

    rng = np.random.default_rng(0)
    results["comparisons"] = {}
    print("\nPaired bootstrap over puzzles (10,000 resamples; seed-averaged groups per puzzle):")
    for item in args.compare:
        a, _, b = item.partition(":")
        diff = hits[a].sum(1) - hits[b].sum(1)
        low, high = bootstrap(diff, rng)
        wins = float((diff > 0).mean())
        results["comparisons"][item] = {"diff": float(diff.sum()), "ci95": [low, high],
                                        "puzzles_better": int((diff > 0).sum()),
                                        "puzzles_worse": int((diff < 0).sum())}
        print(f"  {a} - {b}: {diff.sum():+.1f} groups [95% CI {low:+.1f}, {high:+.1f}] "
              f"(better on {(diff > 0).sum()} puzzles, worse on {(diff < 0).sum()})")

    # 3. Breakdown by category type and by listed position (difficulty color).
    types = np.array([[MERGED_TYPES[0] if (t := category_type(a["answerDescription"], -1, k)) in TYPES[:2] else t
                       for k, a in enumerate(p["record"]["answers"])] for p in first])
    results["category_types"] = types.tolist()
    names = [g.name for g in groups]
    columns = [f"{name}.cosine" for name in names[:1]] + [f"{name}.untrained" for name in names] + names
    print("\n| Category type | Groups | " + " | ".join(columns) + " |")
    print("|---|---:|" + "---:|" * len(columns))
    for t in MERGED_TYPES:
        mask = types == t
        print(f"| {t} | {int(mask.sum())} | " + " | ".join(f"{hits[c][mask].sum():.1f}" for c in columns) + " |")
    print("\n| Listed position | Groups | " + " | ".join(columns) + " |")
    print("|---|---:|" + "---:|" * len(columns))
    for k, color in enumerate(COLORS):
        print(f"| {k + 1} ({color}) | {n} | " + " | ".join(f"{hits[c][:, k].sum():.1f}" for c in columns) + " |")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
