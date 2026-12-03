"""GATv2 quartet scorer: the graph neural network at the heart of the project.

Each puzzle is a graph with one node per word. Node features are frozen word
embeddings; edge features are their cosine similarities (plus optional learned,
spelling, pronunciation, hint and explicit-relationship channels). One residual
GATv2 layer mixes information across the puzzle, then a permutation-invariant
readout scores each candidate quartet from the mean/variance of its members.

With residual=True the readout learns a correction g on top of the cosine
baseline: score = a * cosine_sum + g, where g starts at zero and a is learnable.

With extra_similarities=K, each puzzle also supplies K precomputed 16x16 word
similarity matrices (e.g. ConceptNet Numberbatch, best-matching WordNet senses).
Each is an extra GATv2 edge feature and extra pair statistics for the readout,
and with residual=True an extra baseline term: score = a * cosine_sum
+ sum_k b_k * similarity_sum_k + g.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv

from connections.features.explicit_features import EDGE_FEATURES, NODE_FEATURES
from connections.features.word_channels import WordChannels
from connections.model.decoding import QUARTETS


EDGE_INDEX = torch.tensor(
    [(i, j) for i in range(16) for j in range(16)], dtype=torch.long
).t().contiguous()
# "none" keeps only self-loops: every attention softmax has one entry, so the
# GATv2 layer becomes a nodewise linear map with identical parameters and no
# information flow between words (the no-message-passing control).
GRAPHS = {
    "complete": EDGE_INDEX,
    "none": torch.arange(16, dtype=torch.long).repeat(2, 1),
}



def quartet_cosine_stats(x, groups):
    """Mean, minimum, maximum, and population std of six distinct pairs."""
    members = x[groups]
    pairs = torch.triu_indices(4, 4, offset=1, device=x.device)
    similarities = (members[:, pairs[0]] * members[:, pairs[1]]).sum(dim=-1)
    return torch.stack((
        similarities.mean(dim=1), similarities.amin(dim=1),
        similarities.amax(dim=1), similarities.std(dim=1, unbiased=False),
    ), dim=-1)


def quartet_cosine_sum(x, groups):
    """Sum of the six pairwise cosines per quartet: the zero-parameter baseline score."""
    members = x[groups]
    pairs = torch.triu_indices(4, 4, offset=1, device=x.device)
    return (members[:, pairs[0]] * members[:, pairs[1]]).sum(dim=-1).sum(dim=-1)


def feature_stats(values):
    """Pool members or distinct pair features without depending on word order."""
    return torch.cat((values.mean(1), values.amin(1), values.amax(1),
                      values.std(1, unbiased=False)), dim=-1)


def quartet_pair_sum(values, groups):
    """Sum of a 16x16 pair matrix over each quartet's six distinct pairs."""
    pairs = torch.triu_indices(4, 4, offset=1, device=groups.device)
    return values[groups[:, pairs[0]], groups[:, pairs[1]]].sum(dim=-1)


def quartet_edge_stats(edges, groups):
    """Mean/min/max/std over each quartet's six pairs of a (16, 16, C) edge tensor.

    Returns shape (len(groups), 4 * C): the order-invariant pair summary that the
    readout gets for every extra edge channel (similarity sources, wordplay).
    """
    pairs = torch.triu_indices(4, 4, offset=1, device=groups.device)
    return feature_stats(edges[groups[:, pairs[0]], groups[:, pairs[1]]])


class QuartetGNN(nn.Module):
    """Score all 1,820 quartets of one 16-word puzzle.

    Pipeline: project frozen word vectors to `hidden` dims, one residual GATv2
    layer over the puzzle graph (edge features = cosine plus any enabled extra
    channels), then a Deep Sets readout rho([mean, var] of phi(h) over the four
    members, plus pair statistics) per quartet.

    Args:
        hidden, dropout: width of node states and dropout rate.
        pairwise_features: append mean/min/max/std of the quartet's six input
            cosines to the readout.
        hint_features: extra edge channel marking revealed same-group pairs
            (curriculum only; always zero at evaluation).
        learned_relations: number of trainable 32-d projections whose cosines
            become extra edge channels.
        spelling_features, pronunciation_features: character / phoneme CNNs
            (features/word_channels.py), added to node states and as edges.
        orthographic_features: rule-based node and edge features
            (features/explicit_features.py: anagram, reversal, ...).
        homophone_features: two edge channels from a HomophoneCache.
        graph: "complete" (message passing) or "none" (self-loops only, the
            no-message-passing control with identical parameters).
        input_dim: dimension of the frozen word vectors.
        residual: score = a * cosine_sum (+ sum_k b_k * similarity_sum_k) + rho(...),
            with rho's last layer zero-initialized so the untrained model equals
            the baseline.
        extra_similarities: number K of precomputed 16x16 similarity matrices
            passed to forward() (features/similarity_channels.py).
    """

    def __init__(self, hidden=128, dropout=0.1, pairwise_features=False, hint_features=False,
                 learned_relations=0, spelling_features=False, pronunciation_features=False,
                 orthographic_features=False, homophone_features=False, graph="complete",
                 input_dim=768, residual=False, extra_similarities=0):
        super().__init__()
        if graph not in GRAPHS:
            raise ValueError(f"Unknown graph: {graph}")
        self.residual = residual
        self.extra_similarities = extra_similarities
        self.pairwise_features = pairwise_features
        self.hint_features = hint_features
        self.orthographic_features = orthographic_features
        self.homophone_features = homophone_features
        self.project = nn.Linear(input_dim, hidden)
        self.channels = WordChannels(hidden, spelling_features, pronunciation_features)
        channel_count = int(spelling_features) + int(pronunciation_features)
        self.relations = nn.ModuleList(nn.Linear(input_dim, 32) for _ in range(learned_relations))
        explicit_edges = (len(EDGE_FEATURES) if orthographic_features else 0) + (2 if homophone_features else 0)
        extra_edges = learned_relations + channel_count + explicit_edges + extra_similarities
        self.gat = GATv2Conv(
            hidden, hidden, heads=1, edge_dim=1 + int(hint_features) + extra_edges, dropout=dropout,
            add_self_loops=False,
        )
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.phi = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU())
        self.rho = nn.Sequential(
            nn.Linear(hidden * 2 + (4 if pairwise_features else 0) + extra_edges * 4
                      + (len(NODE_FEATURES) * 4 if orthographic_features else 0), hidden),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.orthographic_project = nn.Linear(len(NODE_FEATURES), hidden) if orthographic_features else None
        if residual:
            # score = a * cosine_sum + g. With g's last layer at zero, the untrained
            # model ranks quartets exactly like the cosine baseline.
            nn.init.zeros_(self.rho[-1].weight)
            nn.init.zeros_(self.rho[-1].bias)
            self.residual_scale = nn.Parameter(torch.tensor(1.0))
            if extra_similarities:
                self.similarity_scales = nn.Parameter(torch.ones(extra_similarities))
        self.register_buffer("edge_index", GRAPHS[graph].clone())
        self.register_buffer("quartets", torch.tensor(QUARTETS, dtype=torch.long))

    def forward(self, x, quartet_ids=None, hints=None, word_inputs=None, similarities=None):
        """Return one score per quartet.

        Args:
            x: (16, input_dim) unit-length word vectors, in puzzle order.
            quartet_ids: optional indices into QUARTETS to score (BCE training
                with sampled negatives); default all 1,820.
            hints: optional (16, 16) 0/1 revealed-membership matrix (curriculum).
            word_inputs: dict from WordTokenizer.encode (needed for spelling,
                pronunciation, orthographic and homophone features).
            similarities: (K, 16, 16) extra similarity matrices when
                extra_similarities=K.
        Returns:
            Tensor of shape (len(quartet_ids) or 1820,) of unnormalized scores.
        """
        # Cached embeddings are unit length, so dot products are cosine similarities.
        source, target = self.edge_index
        edge_attr = (x[source] * x[target]).sum(dim=-1, keepdim=True)
        if (self.channels.spelling is not None or self.channels.pronunciation is not None
                or self.orthographic_features or self.homophone_features) and word_inputs is None:
            raise ValueError("Enabled word channels require tokenized word_inputs")
        channels = self.channels(word_inputs) if word_inputs is not None else []
        relationship_vectors = [F.normalize(layer(x), dim=-1) for layer in self.relations]
        relationship_vectors += [F.normalize(channel, dim=-1) for channel in channels]
        if relationship_vectors:
            edge_attr = torch.cat([edge_attr] + [
                (z[source] * z[target]).sum(-1, keepdim=True) for z in relationship_vectors
            ], dim=-1)
        explicit = []
        if self.orthographic_features:
            explicit.append(word_inputs['orthographic_edges'])
        if self.homophone_features:
            explicit.append(word_inputs['homophone_edges'])
        if self.extra_similarities:
            if similarities is None or similarities.shape != (self.extra_similarities, 16, 16):
                raise ValueError(f"Expected {self.extra_similarities} similarity matrices of shape 16x16")
            explicit.extend(values.unsqueeze(-1) for values in similarities)
        if explicit:
            edge_attr = torch.cat([edge_attr] + [values[source, target] for values in explicit], dim=-1)
        if self.hint_features:
            membership = torch.zeros_like(edge_attr[:, :1]) if hints is None else hints[source, target, None]
            edge_attr = torch.cat((edge_attr, membership), dim=-1)
        h = self.project(x) + sum(channels)
        if self.orthographic_project is not None:
            h = h + self.orthographic_project(word_inputs['orthographic_nodes'])
        h = F.relu(h)
        h = self.norm(h + self.dropout(F.elu(self.gat(h, self.edge_index, edge_attr))))
        groups = self.quartets if quartet_ids is None else self.quartets[quartet_ids]
        members = self.phi(h)[groups]
        # Variance supplies explicit within-group interactions. A nearly linear
        # sum-only scorer can assign similar total scores to every partition.
        pooled = torch.cat((members.mean(dim=1), members.var(dim=1, unbiased=False)), dim=-1)
        if self.pairwise_features:
            pooled = torch.cat((pooled, quartet_cosine_stats(x, groups)), dim=-1)
        if relationship_vectors:
            pooled = torch.cat([pooled] + [quartet_cosine_stats(z, groups)
                                          for z in relationship_vectors], dim=-1)
        if self.orthographic_features:
            pooled = torch.cat((pooled, feature_stats(word_inputs['orthographic_nodes'][groups])), dim=-1)
        if explicit:
            pooled = torch.cat([pooled] + [quartet_edge_stats(values, groups) for values in explicit], dim=-1)
        scores = self.rho(pooled).squeeze(-1)
        if self.residual:
            scores = scores + self.residual_scale * quartet_cosine_sum(x, groups)
            if self.extra_similarities:
                scores = scores + sum(scale * quartet_pair_sum(values, groups)
                                      for scale, values in zip(self.similarity_scales, similarities))
        return scores
