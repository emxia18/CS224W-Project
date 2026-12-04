"""Per-puzzle concept nodes from neighbor caches (build_phrase_cache / build_neighbor_cache).

For one puzzle, every neighbor (phrase partner, ConceptNet concept, Wiktionary
category) shared by MIN..MAX of its 16 words becomes a concept node. Its features
are its source (one-hot), how many puzzle words it links (one-hot), and how rare
it is across the whole puzzle vocabulary (log inverse frequency).
"""

import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch


class ConceptSource:
    """A neighbor cache as a binary word x neighbor matrix plus per-neighbor IDF.

    directory holds embeddings.npz / word_to_row.json from build_phrase_cache.py
    or build_neighbor_cache.py.

    idf_reference: optional directory of the same source built over another
    vocabulary (the cache a model was trained with). IDF values are then taken
    from it by neighbor label (partners.json), so a cache rebuilt to cover new
    puzzle words gives the trained model the same concept features for every
    neighbor it already knew; neighbors absent from the reference get the
    rarest value, log(reference words / 1).
    """

    def __init__(self, directory, idf_reference=None):
        directory = Path(directory)
        self.matrix = (sparse.load_npz(directory / "embeddings.npz") > 0).astype(np.float32).tocsr()
        self.rows = json.loads((directory / "word_to_row.json").read_text())
        self.idf = self._idf(self.matrix)
        if idf_reference is not None:
            reference = ConceptSource(idf_reference)
            known = dict(zip(json.loads((Path(idf_reference) / "partners.json").read_text()), reference.idf))
            rarest = np.float32(np.log(reference.matrix.shape[0]))
            labels = json.loads((directory / "partners.json").read_text())
            self.idf = np.array([known.get(label, rarest) for label in labels], dtype=np.float32)
        self.directory = str(directory)

    @staticmethod
    def _idf(matrix):
        frequency = np.asarray(matrix.sum(axis=0)).ravel()
        return np.log(matrix.shape[0] / np.maximum(frequency, 1)).astype(np.float32)


def parse_sources(items, idf_references=None):
    """NAME=DIR strings -> {name: ConceptSource}, in order.

    idf_references: optional {name: DIR} of reference caches (see ConceptSource)."""
    sources = {}
    for item in items:
        name, sep, directory = item.partition("=")
        if not sep or name in sources:
            raise ValueError(f"Expected unique NAME=DIR, got {item!r}")
        sources[name] = ConceptSource(directory, (idf_references or {}).get(name))
    return sources


def feature_dim(n_sources, min_count, max_count):
    """Concept feature width: source one-hot + word-count one-hot + 1 IDF value."""
    return n_sources + (max_count - min_count + 1) + 1


def puzzle_concepts(words, sources, min_count=2, max_count=8):
    """Concept nodes for one puzzle.

    Every neighbor linked to min_count..max_count of the 16 words becomes a node.
    Returns {"incidence": (C, 16) 0/1, "features": (C, F), "kind": (C,) source
    index}, with C = 0 when no neighbor qualifies.
    """
    blocks, features, kinds = [], [], []
    n = len(sources)
    for k, source in enumerate(sources.values()):
        block = source.matrix[[source.rows[w] for w in words]].toarray().T  # (P, 16)
        counts = block.sum(axis=1)
        keep = np.flatnonzero((counts >= min_count) & (counts <= max_count))
        if len(keep) == 0:
            continue
        block = block[keep]
        one_hot_source = np.zeros((len(keep), n), np.float32)
        one_hot_source[:, k] = 1
        one_hot_count = np.zeros((len(keep), max_count - min_count + 1), np.float32)
        one_hot_count[np.arange(len(keep)), counts[keep].astype(int) - min_count] = 1
        idf = source.idf[keep][:, None] / 10.0
        blocks.append(block)
        features.append(np.concatenate([one_hot_source, one_hot_count, idf], axis=1))
        kinds.append(np.full(len(keep), k))
    if not blocks:
        return {"incidence": torch.zeros(0, 16), "features": torch.zeros(0, feature_dim(n, min_count, max_count)),
                "kind": torch.zeros(0, dtype=torch.long)}
    return {"incidence": torch.tensor(np.concatenate(blocks)),
            "features": torch.tensor(np.concatenate(features)),
            "kind": torch.tensor(np.concatenate(kinds), dtype=torch.long)}
