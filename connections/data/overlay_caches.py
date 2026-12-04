"""Give rebuilt dense caches the original vectors for every word both caches cover.

Caches rebuilt over data/processed_fresh (to cover fresh-test words) differ from
the training caches for shared words in two ways: out-of-vocabulary words get a
different random vector (the generator is consumed in vocabulary order), and
MPNet encodings differ by float noise (~1e-7) from batching. This copies the
training cache's vectors into the rebuilt cache for every shared word (or, for
the homophone cache, every shared candidate), in place, so a frozen model sees
exactly its training inputs for known words. Sparse caches (phrase, neighbor)
need no overlay: their links are vocabulary-independent, and the concept IDF is
taken from the training cache by label (ConceptSource idf_reference).

  python -m connections.data.overlay_caches --original data/embeddings --rebuilt data/embeddings-fresh
"""

import argparse
import json
from pathlib import Path

import numpy as np

SINGLE = ("fasttext-crawl", "numberbatch")
SENSES = ("senses/wordnet-mpnet",)
HOMOPHONES = (("homophones-test", "homophones-test"),)


def overlay_single(original, rebuilt):
    a = np.load(original / "embeddings.npy")
    rows_a = json.loads((original / "word_to_row.json").read_text())
    b = np.load(rebuilt / "embeddings.npy")
    rows_b = json.loads((rebuilt / "word_to_row.json").read_text())
    shared = [w for w in rows_b if w in rows_a]
    changed = int((b[[rows_b[w] for w in shared]] != a[[rows_a[w] for w in shared]]).any(1).sum())
    b[[rows_b[w] for w in shared]] = a[[rows_a[w] for w in shared]]
    np.save(rebuilt / "embeddings.npy", b, allow_pickle=False)
    return len(shared), changed


def overlay_senses(original, rebuilt):
    a = np.load(original / "senses.npy")
    rows_a = json.loads((original / "word_to_rows.json").read_text())
    b = np.load(rebuilt / "senses.npy")
    rows_b = json.loads((rebuilt / "word_to_rows.json").read_text())
    shared, changed = 0, 0
    for word, rows in rows_b.items():
        if word in rows_a:
            if len(rows_a[word]) != len(rows):
                raise ValueError(f"{word}: sense count differs between caches")
            shared += 1
            changed += int((b[rows] != a[rows_a[word]]).any())
            b[rows] = a[rows_a[word]]
    np.save(rebuilt / "senses.npy", b, allow_pickle=False)
    return shared, changed


def candidate_rows(directory):
    return {c: r for entry in json.loads((directory / "words.json").read_text()).values()
            for c, r in zip(entry["candidates"], entry["rows"])}


def overlay_homophones(original, rebuilt):
    a = np.load(original / "vectors.npy")
    b = np.load(rebuilt / "vectors.npy")
    rows_a, rows_b = candidate_rows(original), candidate_rows(rebuilt)
    shared = [c for c in rows_b if c in rows_a]
    changed = int((b[[rows_b[c] for c in shared]] != a[[rows_a[c] for c in shared]]).any(1).sum()) if shared else 0
    if shared:
        b[[rows_b[c] for c in shared]] = a[[rows_a[c] for c in shared]]
    np.save(rebuilt / "vectors.npy", b, allow_pickle=False)
    return len(shared), changed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    args = parser.parse_args()
    jobs = ([(name, name, overlay_single) for name in SINGLE] + [(name, name, overlay_senses) for name in SENSES]
            + [(a, b, overlay_homophones) for a, b in HOMOPHONES])
    for original, rebuilt, function in jobs:
        shared, changed = function(args.original / original, args.rebuilt / rebuilt)
        print(f"{rebuilt}: {shared} shared entries, {changed} replaced with the original vectors")
        metadata_path = args.rebuilt / rebuilt / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["overlaid_from"] = str(args.original / original)
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
