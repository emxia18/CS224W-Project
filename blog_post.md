# Teaching a Graph Neural Network to Play NYT *Connections*

### What 1,265 puzzles taught us about word similarity, message passing, and when a GNN is really doing the work

*Emily Xia and Eric Chen · Stanford CS 224W: Machine Learning with Graphs*

---

You know the feeling. Sixteen words stare back at you: DRUM, EGG, HONOR, CALIFORNIA, PUMP, MULE… You're sure four of them go together, you submit, and the game says **"One away…"**

The New York Times' *Connections* is a daily puzzle: split 16 words into four hidden groups of four. The groups can be anything. Some are synonyms (MINT, NEW, ORIGINAL, UNUSED: *in pristine condition*). Some are fill-in-the-blanks (DRUM, EGG, HONOR, CALIFORNIA: *___ ROLL*). Some are wordplay (INDY, METTLE, SEOUL, WRAP: *sound like music genres*). Some need trivia (COUNTRYMAN, EAR, FRIEND, ROMAN: *singular nouns in a famous "Julius Caesar" line*). And every board has **red herrings**, words that seem to fit a group but don't.

We wanted to know whether a graph neural network could learn to solve these puzzles. More precisely: **if we treat each puzzle as a graph of words, does passing messages between the words help find the groups?**

Here's what we found:

- **On 613 puzzles published after our dataset ended, our best model recovers 47.0% of the groups and fully solves about 1 in 4 puzzles.** Plain word-embedding similarity gets 25.9%.
- **Better word features were the biggest win.** Adding knowledge sources raised the score more than any architecture change did.
- **The GNN still matters.** Training it adds +164 groups on the fresh puzzles, and a careful control shows that removing message passing hurts.
- **One finding surprised us.** Our best model adds "concept nodes" to each puzzle's graph. It works, but a control shows that most of the gain comes from a simple *group-level readout*, not from message passing between words and concepts.

This post walks through the whole project: the data, why a graph fits the task, what failed, what worked, and the code behind it.

---

## 1. The task and the data

### The dataset

We use the [tm21cy/NYT-Connections](https://huggingface.co/datasets/tm21cy/NYT-Connections) dataset: **652 puzzles** from June 2023 to March 2025. Each one has 16 words and four answer groups, each with a description like "___ ROLL".

Our splits are **chronological**: we sort the puzzles by date and use the first 456 for training, the next 98 for validation and the last 98 for test. The model is always evaluated on puzzles published *after* everything it trained on, which is what deploying it would look like. A random split would leak recurring themes and the puzzle editors' habits from the future into training.

There's one trap in the raw file: it lists each puzzle's words *in answer order*, so the first four words are always a group. We shuffle every board with a fixed seed. The model only ever sees the 16 shuffled words. The answers are the training labels, and the category descriptions are never model inputs.

```python
records.sort(key=lambda r: datetime.strptime(r["date"], "%Y/%m/%d"))
shuffle_rng = random.Random(42)
for record in records:
    shuffle_rng.shuffle(record["words"])          # the raw file lists words in answer order

SPLITS, start = {}, 0
for name, size in {"train": 456, "val": 98, "test": 98}.items():
    SPLITS[name] = records[start:start + size]
    start += size
```

Later we added a second, much larger test set: **613 puzzles published from March 2025 to December 2026** (section 8).

### Why it's hard

How many ways can you split 16 words into four unordered groups of four?

16! / (4!⁴ · 4!) = **2,627,625**

Guessing a random partition recovers about 0.009 groups per puzzle. And the difficulty isn't only combinatorial:

- **Red herrings are deliberate.** A board might contain five plausible shoes, and the fifth belongs somewhere else.
- **Groups work in very different ways.** Meaning, phrase completion, spelling, sound and trivia each need a different kind of knowledge.
- **The intended meaning is often a rare one.** STAFF, REST and NOTE are everyday words, but here they're sheet music. FLAT, MULE, PUMP and SLIDE are *shoes*.

**Metric.** We count **groups recovered**: how many of a puzzle's four groups the model gets exactly right, summed over the split (out of 392 for 98 puzzles). We also report **puzzles fully solved**.

---

## 2. Why model a puzzle as a graph?

A puzzle is naturally a graph: **one node per word**, with an edge between every pair carrying how related the two words are, by several different measures.

![The final model pipeline](figures/pipeline.png)

Three properties of the task make a GNN a good fit:

1. **Meaning depends on context.** Whether PUMP means a shoe, a gas pump or a verb depends on what else is on the board. A word's representation should depend on the *other 15 words*, which is exactly what message passing computes. With attention (we use GATv2), each word can learn *which* other words on this board to listen to.
2. **The output is a structure.** We aren't classifying words. We pick four disjoint groups, a partition of the nodes. That calls for a model that scores *sets* of nodes and a decoder that respects the constraint that every word is used exactly once.
3. **Order shouldn't matter.** Shuffling the board shouldn't change the answer. GNNs over a complete graph are permutation-equivariant, and we score each candidate group with a permutation-invariant Deep Sets readout.

The basic unit is a **quartet**, a candidate group of four words. There are C(16,4) = **1,820** quartets per puzzle. Every model in this project outputs one score per quartet, and a partition's score is the sum of its four quartet scores.

> **Graph ML framing:** a quartet is a 4-node *hyperedge*, and solving the puzzle is choosing 4 disjoint hyperedges that cover all 16 nodes. Keep this framing in mind; it comes back at the end.

---

## 3. The first attempt fails, and why that was useful

Our first model was the obvious one: fixed sentence-transformer (MPNet) embeddings as node features, one GATv2 layer over the complete 16-word graph, a readout for each quartet, and a binary cross-entropy loss ("is this quartet a real group?") over all 1,820 quartets.

We compared it with a baseline that has **no parameters at all**: score each quartet by the sum of its six pairwise cosine similarities, then decode.

| Model (validation, 392 groups) | Groups recovered |
|---|---:|
| Random partition | 0.9 |
| **Cosine sum, no training** | **55** |
| GATv2, trained with BCE (5 seeds) | 50.6 ± 3.8 |

**The trained GNN lost to plain cosine similarity.** It had cosine statistics as inputs, so it could have reproduced the baseline. Instead, training on 456 puzzles made it worse, and it overfit within 2–4 epochs.

This turned out to be the most useful result of the project. It showed three problems:

1. **The loss didn't match the task.** BCE judges each quartet on its own, but the answer is a *partition*. A quartet scoring 0.9 is useless if it conflicts with three better groups.
2. **The model started from scratch.** With 456 puzzles, it can't relearn "similar words go together" and also learn the exceptions.
3. **The features were weak.** We fixed this later (section 5).

---

## 4. Fix #1: score whole partitions

### Exact decoding

Given 1,820 quartet scores, what's the best partition? Greedy decoding (take the top quartet, then the best one that doesn't overlap, and so on) is easily fooled: one strong red herring can break up every true group.

Instead, we search all 2.6 million partitions **exactly** with dynamic programming over subsets of words, stored as 16-bit masks. To count each partition only once, the group containing the *lowest-numbered remaining word* is always chosen first:

```python
@lru_cache(maxsize=None)
def partition_options(mask):
    """(quartet id, remaining mask) choices for a word subset, anchored on its first word."""
    remaining = [i for i in range(16) if mask & (1 << i)]
    options = []
    for rest in combinations(remaining[1:], 3):
        group = (remaining[0], *rest)
        options.append((QUARTET_IDS[group], mask ^ sum(1 << i for i in group)))
    return options


def decode(scores):
    """Quartet indices of the maximum-total-score partition (exact dynamic program)."""
    choices = {}

    @lru_cache(maxsize=None)
    def solve(mask):
        if mask == 0:
            return 0.0
        best, choice = max((float(scores[index]) + solve(rest), (index, rest))
                           for index, rest in partition_options(mask))
        choices[mask] = choice
        return best

    solve(FULL_MASK)
    groups, mask = [], FULL_MASK
    while mask:
        index, mask = choices[mask]
        groups.append(index)
    return groups
```

It runs in milliseconds, and it matters a lot: on our final model, exact decoding recovers **184.6 groups vs 124.6 for greedy** on validation, the same scores decoded two ways.

### A CRF loss over all 2.6 million partitions

If we decode partitions, we should train on partitions. We use a **conditional random field (CRF)** loss: maximize the probability of the true partition among *all* partitions:

> loss = log Z − score(gold partition), where log Z = log Σ_P exp(Σ_{q ∈ P} s_q)

Summing over 2.6 million partitions sounds expensive, but log Z uses the same recursion as the decoder with `max` replaced by `logsumexp`. We vectorize it bottom-up over subsets of 4, 8, 12 and 16 words, so it's exact and differentiable:

```python
def log_partition(scores):
    """log Z over all 2,627,625 partitions for scores of shape (..., 1820); differentiable."""
    leaf_ids, steps = _crf_tables()          # precomputed index tables for subset sizes 4, 8, 12, 16
    log_z = scores[..., leaf_ids]
    for quartets, rests in steps:
        log_z = torch.logsumexp(scores[..., quartets] + log_z[..., rests], dim=-1)
    return log_z[..., 0]


def crf_loss(scores, positives):
    """Negative log-likelihood of the gold partition (positives: its 4 quartet ids)."""
    return log_partition(scores) - scores.gather(-1, positives).sum(-1)

# Sanity check: with all scores zero, Z counts the partitions.
assert math.isclose(log_partition(torch.zeros(1820)).item(), math.log(2_627_625), rel_tol=1e-6)
```

Training and decoding now optimize the same thing.

## Fix #2: start from the baseline (a residual scorer)

The second fix is simple. Since cosine similarity is a strong baseline, we **start the model there and learn only a correction**:

> s_q = a · cos_q + Σ_k b_k · sim_{k,q} + g_q

Here cos_q and sim_{k,q} are sums over the quartet's six word pairs, a and b_k are scalar weights, and g_q is the GNN's output. We fit a and b_k on the training puzzles first (the CRF loss is convex in them), and we **initialize the last layer of g to zero**. So the untrained model *is* the weighted baseline, and training can only move it from there.

```python
if residual:
    nn.init.zeros_(self.rho[-1].weight)        # the correction g starts at exactly zero
    nn.init.zeros_(self.rho[-1].bias)
    self.residual_scale = nn.Parameter(torch.tensor(1.0))
    self.similarity_scales = nn.Parameter(torch.ones(extra_similarities))
...
scores = self.rho(pooled).squeeze(-1)                        # the GNN's correction g_q
scores = scores + self.residual_scale * quartet_cosine_sum(x, groups)
scores = scores + sum(scale * quartet_pair_sum(values, groups)
                      for scale, values in zip(self.similarity_scales, similarities))
```

Together, the two fixes turned a loss into a win:

| Embedding (validation) | Cosine, no training | GATv2 + BCE | **GATv2 + residual + CRF** |
|---|---:|---:|---:|
| MPNet | 55 | 45.6 | **59.8** |
| fastText | 106 | 81.6 | **116.8** |

**Lesson:** when a strong baseline exists, don't make the network rediscover it. Build it in and learn the residual.

---

## 5. The biggest win: better word features

That table also shows something striking: **fastText**, a word-vector model from 2017 trained on web text, nearly doubles the untrained baseline from MPNet (106 vs 55 groups). We tested eight embeddings, including recent LLM-based embedders, and **fastText beat them all**:

| Embedding | Cosine baseline, validation groups |
|---|---:|
| **fastText crawl-300d** | **106** |
| mxbai-embed-large | 68 |
| bge-large-en-v1.5 | 67 |
| e5-large-v2 | 66 |
| MPNet | 55 |
| Qwen3-Embedding-8B | 53 |

Sentence encoders are built to represent *sentences*. For a single word without context, they tend to fall back on its most common meaning and on surface features. fastText's vectors capture how words are used across the web, which turns out to be closer to how *Connections* links words.

Looking at the model's mistakes, we saw three recurring failures and added a word-similarity source for each.

| Failure | Example | What we added |
|---|---|---|
| **One vector per word misses rare senses** | STAFF, REST, NOTE as sheet music | **WordNet senses:** each definition encoded with MPNet; two words are compared by their *best-matching* senses |
| **No world knowledge** | Thematic groups | **ConceptNet Numberbatch:** word vectors built from a knowledge graph |
| **Fill-in-the-blanks share no meaning** | DRUM, EGG, HONOR, CALIFORNIA (___ ROLL) | **Phrase completion** from Numberbatch phrases and all 13M English Wikipedia titles |
| **Wordplay** | INDY, METTLE, SEOUL, WRAP | **Rule-based features** (anagrams, reversals, shared prefixes, one-letter edits, same pronunciation) and **homophone meanings** (METTLE → *metal*) |

Each source becomes a 16 × 16 similarity matrix per puzzle. These matrices are both edge features for the GNN and extra terms in the baseline score.

The phrase-completion feature is a nice example of using the *puzzle's* structure. From a phrase list, each word gets "partners": `drum_roll` gives DRUM the partner "followed by *roll*". Two words on a board are linked if they share a partner that **3 to 5** of the 16 words share: a real group plus at most one red herring. Partners shared by more words (like "preceded by *the*") are too generic.

```python
class PhraseChannel:
    """1 if two words share a partner linked to 3-5 of the puzzle's words, else 0."""

    def __init__(self, source):
        self.matrix_all = source["matrix"].tocsr()          # sparse word x partner incidence

    def matrix(self, words):
        block = self.matrix_all[[ROW[w] for w in words]]
        counts = np.asarray(block.sum(axis=0)).ravel()      # how many of the 16 words share each partner
        block = block[:, np.flatnonzero((counts >= 3) & (counts <= 5))]
        sims = ((block @ block.T).toarray() > 0).astype(np.float32)
        np.fill_diagonal(sims, 1.0)
        return sims
```

That one rule **doubled the phrase-completion groups recovered** and lifted the trained model from 150.6 to 174.0 validation groups. Making the link specific to the puzzle mattered: a plain, board-independent version of the same partner data gave about a quarter of the gain on training puzzles (+17 vs +63 groups).

Here's the progression on validation. Grey bars are the untrained weighted similarity score; blue bars are the trained GNN on top of it:

![Validation groups as features are added](figures/progress.png)

Two patterns stand out:

- **Better features raise everything.** The untrained score goes from 55 to 153 groups.
- **The GNN adds on top of the features, and it adds more as they get richer.** On fastText alone, training adds about 11 groups. With all the sources, it adds about 30.

---

## 6. The final model

Putting it together:

1. **Nodes:** 16 words with fixed fastText vectors (projected to 128 dimensions) plus wordplay node features (length, palindrome, vowel fraction, …).
2. **Edges:** a complete directed graph with **14 edge channels**: fastText cosine, 7 wordplay relations, 2 homophone channels, and the 4 other similarity sources (WordNet senses, Numberbatch, and the two phrase-completion sources).
3. **Message passing:** one GATv2 layer with edge features, used residually: h ← LayerNorm(h + Dropout(ELU(GATv2(h, E)))).
4. **Quartet readout (Deep Sets):** for each of the 1,820 quartets, pool the mean *and variance* of its members' embeddings, plus mean, min, max and standard deviation of every edge channel over its six pairs. An MLP turns this into the correction g_q. (The variance term matters: with only sums, every partition would get almost the same total, because each partition contains all 16 words exactly once.)
5. **Residual scoring + CRF loss + exact decoding**, as above.

```python
def forward(self, x, word_inputs, similarities):
    """x: (16, 300) unit vectors; returns (1820,) quartet scores."""
    source, target = self.edge_index
    explicit = [word_inputs["orthographic_edges"], word_inputs["homophone_edges"]]
    explicit.extend(values.unsqueeze(-1) for values in similarities)
    edge_attr = torch.cat([(x[source] * x[target]).sum(-1, keepdim=True)]
                          + [values[source, target] for values in explicit], dim=-1)

    h = F.relu(self.project(x) + self.orthographic_project(word_inputs["orthographic_nodes"]))
    h = self.norm(h + self.dropout(F.elu(self.gat(h, self.edge_index, edge_attr))))   # message passing

    members = self.phi(h)[self.quartets]                                   # (1820, 4, hidden)
    pooled = torch.cat((members.mean(1), members.var(1, unbiased=False),
                        quartet_cosine_stats(x, self.quartets),
                        feature_stats(word_inputs["orthographic_nodes"][self.quartets]))
                       + tuple(quartet_edge_stats(v, self.quartets) for v in explicit), dim=-1)
    scores = self.rho(pooled).squeeze(-1)                                  # the correction g_q
    ...                                                                    # + residual baseline
    return scores
```

It has only **134,534 parameters** and trains in about 10 minutes per seed on one CPU thread: one CRF step per puzzle, AdamW, 8 epochs, keeping the epoch with the best validation score.

### Does message passing help? A controlled test

It's easy to claim "the GNN helps" when the comparison is against a weaker model. We wanted a **controlled** test: the *same* model, with the same parameters, but each word only attends to itself (a graph with only self-loops). Then each attention softmax has one entry, and no information flows between words.

Removing message passing cost **6.4 groups (95% CI [−12.8, −0.4])** on validation. That's a modest effect, but a real one.

> **On statistics:** puzzles differ a lot in difficulty, so we compare models with a **paired bootstrap over puzzles**: resample puzzles with replacement and recompute the summed difference. We report every trained model as the mean of 5 seeds; a single seed varies by up to 10 groups.
>
> ```python
> def paired_bootstrap(diff, samples=10_000, seed=0):
>     """95% CI of the summed per-puzzle difference, resampling puzzles with replacement."""
>     rng = np.random.default_rng(seed)
>     totals = diff[rng.integers(0, len(diff), (samples, len(diff)))].sum(1)
>     return np.percentile(totals, 2.5), np.percentile(totals, 97.5)
> ```

### What message passing buys you: an example

Here's a validation puzzle from October 29, 2024. The untrained similarity score gets 1 of 4 groups; the trained GNN gets all 4.

![Puzzle 2024-10-29: untrained vs trained](figures/puzzle_2024-10-29_solution.png)

The untrained score is fooled by FELLOW. It's a near-synonym of COUNTRYMAN and FRIEND, so it gets pulled into that group, and everything else falls apart. The trained model realizes that FELLOW fits better with ATTENDING, INTERN and RESIDENT (*medical roles*), which frees COUNTRYMAN, FRIEND, ROMAN and EAR to form the "Friends, Romans, countrymen, lend me your ears" group. Solving the puzzle meant reasoning about the board as a whole.

### The one-time test

We froze the configuration and evaluated it **once** on the 98-puzzle test split:

| Model (test, 392 groups) | Groups | Accuracy | Puzzles solved / 98 |
|---|---:|---:|---:|
| fastText cosine, no training | 112 | 28.6% | 12 |
| All sources, weights fit on train, no GNN | 139 | 35.5% | 19 |
| **Final model (mean of 5 seeds)** | **152.4 ± 1.9** | **38.9%** | **21.2** |

That's **+40.4 groups over fastText cosine (95% CI [+19.0, +61.4])**.

The test also humbled us: on validation, the same model scored 184.6. The test puzzles aren't harder for the baseline (fastText cosine does *better* on test, 112 vs 106), so the gap reflects all the choices we made by looking at validation. And on 98 puzzles, the gain from training over the untrained weighted score (+13.4) had a confidence interval that just included zero. Keep that in mind; the fresh test in section 8 revisits it.

---

## 7. Thematic groups and heterogeneous graphs

After the test, the most common misses were **thematic** groups: FLAT, MULE, PUMP, SLIDE (shoes); FLUKE, MULLET, SOLE, TANG (fish); POUND, REAL, SOL, YUAN (currencies).

Pairwise similarity has a basic limitation here. It can say "MULE is a bit related to PUMP" and "PUMP is a bit related to SLIDE". It can't say **"one hidden category explains exactly these four words."** That's a statement about a *set*, not about pairs.

So we gave the graph a second node type.

### Option 1: concept nodes in each puzzle's graph

For each puzzle, we look up every word's neighbors in four knowledge sources:

- phrase partners from Numberbatch and Wikipedia titles
- ConceptNet 5.7 concepts linked by any meaningful edge (*IsA*, *HasProperty*, *PartOf*, …)
- Wiktionary topical categories ("Footwear", "Fish")

Any neighbor shared by **3 to 8** of the puzzle's 16 words becomes a **concept node** (a median of 181 per puzzle). Each concept node's features are its source, how many puzzle words it links, and how rare it is across the vocabulary.

The result is a **heterogeneous graph** with word nodes and concept nodes. Messages flow **word → concept → word → concept**, with separate weights per source (relation type). Then comes the key piece, a **group-level readout**: each concept gets a learned score s_c, and each quartet gains the scores of all concepts linked to **all four** of its words:

> s_q ← s_q + Σ_c s_c · 𝟙[concept c links all four words of q]

```python
def concept_scores(self, x, graph):
    """One scalar per concept after word -> concept -> word -> concept message passing."""
    incidence, kind = graph["incidence"], graph["kind"]          # (C, 16) links, (C,) source type
    concept_degree = incidence.sum(1, keepdim=True).clamp(min=1)
    word_degree = incidence.sum(0).clamp(min=1).unsqueeze(-1)
    words = F.relu(self.word_in(x))
    relayed = torch.einsum("wh,khd->kwd", words, self.word_to_concept[0])[kind]   # per-source weights
    concepts = F.relu(self.concept_in(graph["features"])
                      + (incidence.unsqueeze(-1) * relayed).sum(1) / concept_degree)
    sent = torch.einsum("ch,chd->cd", concepts, self.concept_to_word[kind])
    words = F.relu(words + incidence.t() @ sent / word_degree)
    relayed = torch.einsum("wh,khd->kwd", words, self.word_to_concept[1])[kind]
    concepts = F.relu(concepts + (incidence.unsqueeze(-1) * relayed).sum(1) / concept_degree)
    return self.score(concepts).squeeze(-1)

def forward(self, x, word_inputs, similarities):
    scores = self.base(x, word_inputs, similarities)
    graph = word_inputs["concept_graph"]
    covers_all = graph["incidence"][:, self.base.quartets].prod(-1)     # (C, 1820): c links all 4?
    return scores + self.concept_scores(x, graph) @ covers_all
```

As before, the score head starts at zero, so the untrained model equals the base model. On validation, concept nodes reached **198.2 ± 2.5 groups**, up from 190.2 for the same base without them, and every seed beat every base seed.

### Option 2: one global graph (a negative result)

We also tried the "classic" graph ML approach: a single **global** graph of all 5,435 puzzle words and about 153,000 concept nodes, plus "same group" edges from training answers. We trained it with heterogeneous GraphSAGE/GAT for link prediction, with careful out-of-fold stacking to avoid leakage.

**It learned nothing beyond its input features** (pair AUC 0.782 vs 0.780). This makes sense in hindsight: a global embedding gives PUMP *one* vector. But PUMP is a shoe on one board and a gas station on another. **Context depends on the puzzle**, so the graph should be built per puzzle.

---

## 8. A fresh test set, and a control that changed our conclusion

By now we had a problem. The 98-puzzle test was used up, and our best model (concept nodes) had only ever been measured on validation, which had guided dozens of decisions. Validation had already overstated the final model by about 30 groups.

So we built a **fresh test set**: every NYT puzzle from 2025-03-25 to 2026-12-04, from a [community archive](https://github.com/Eyefyre/NYT-Connections-Answers) pinned to a fixed commit. (It matches the Hugging Face dataset on 650 of the 652 puzzles they share.) That gives **613 puzzles, 2,452 groups**, six times the old test set. 45% of the word slots hold words the model never saw in training or validation.

We also asked a sharper question. Concept nodes do two things at once:

1. **Message passing** between words and concepts.
2. A **readout** that rewards quartets fully covered by a concept.

Does the gain need (1), or is (2) enough? We added a control, `concepts_nomp`: identical parameters and initialization, but each concept is scored **only from its own features** (source, number of linked words, rarity), with no word ↔ concept passes.

```python
def concept_scores(self, x, graph):
    if not self.message_passing:               # control: each concept from its own features only
        concepts = self.dropout(F.relu(self.concept_in(graph["features"])))
        return self.score(self.dropout(concepts)).squeeze(-1)
    ...                                        # full word -> concept -> word -> concept passes
```

**Before scoring anything**, we wrote down the models, the comparisons, and how we'd interpret each result. We froze four models (5 seeds each), checked that every checkpoint reproduced its validation score, and scored the fresh split exactly once.

### Results

| Model (fresh test) | Groups / 2,452 | Accuracy | Puzzles solved / 613 |
|---|---:|---:|---:|
| fastText cosine, no training | 634 | 25.9% | 46 |
| Final model's sources, no training | 868 | 35.4% | 98 |
| + ConceptNet, no training | 913 | 37.2% | 107 |
| **Final model** | 1032.2 ± 13.7 | 42.1% | 137.2 |
| Final + ConceptNet similarity | 1089.8 ± 14.8 | 44.4% | 150.2 |
| Concept nodes, **no message passing** (control) | 1137.0 ± 23.2 | 46.4% | 161.4 |
| **Concept nodes (best model)** | **1153.4 ± 22.0** | **47.0%** | **164.4** |

Paired bootstrap over the 613 puzzles:

| Comparison | Δ groups | 95% CI |
|---|---:|---|
| Final model − fastText cosine | +398.2 | [+335.6, +460.6] |
| Final model − its untrained score | +164.2 | [+120.8, +208.8] |
| Concept nodes − final model | +121.2 | [+81.2, +161.8] |
| Concept nodes − their base (final + ConceptNet) | +63.6 | [+29.6, +98.8] |
| Control (no message passing) − base | +47.2 | [+15.2, +78.4] |
| **Concept nodes − control (message passing)** | **+16.4** | **[−11.6, +45.6]** |

### What this tells us

**1. The final model generalizes.** It scores 42.1% on 613 new puzzles, *better* than its 38.9% on the old test, and these puzzles aren't easier for the baseline (fastText cosine: 25.9% vs 28.6%).

**2. Training clearly helps.** On the old test, the gain from training over the untrained score was +13.4 groups with a CI that included zero. With six times more puzzles, it's **+164 groups, clearly above zero**. The knowledge sources contribute more, but the GNN's contribution is real.

**3. Concept nodes hold up.** +121 groups over the final model (+4.9 points), a CI far from zero.

**4. But the gain mostly isn't message passing.** Of the +63.6 groups concept nodes add over their base, **the control already gets +47.2**, without any word ↔ concept propagation. Message passing adds the remaining +16.4, with a CI that includes zero. By the rule we set in advance, **we can't credit the gain to heterogeneous message passing.** The point estimate favors it (it beats the control on 4 of 5 seeds), so there may be a small effect, but 613 puzzles can't confirm it.

What *does* work is the **group-level readout**: "a rare ConceptNet concept that links exactly these four words is strong evidence that they're a group." In graph terms, it's a **learned hyperedge feature**. Remember the framing from section 2: the puzzle is a choice of four hyperedges. The single most useful thing we added was a better way to score a hyperedge directly, not more propagation between nodes.

### Where the gains come from

| Category type (fresh test) | Groups | fastText cosine | Final model | Concept nodes |
|---|---:|---:|---:|---:|
| Semantic or thematic | 1,975 | 594 | 880.6 | 975.0 |
| Phrase completion | 205 | 17 | 85.2 | 101.4 |
| Spelling / transformation | 221 | 19 | 48.8 | 56.8 |
| Sound / pronunciation | 51 | 4 | 17.6 | 20.2 |

| Difficulty | Groups | fastText cosine | Final model | Concept nodes |
|---|---:|---:|---:|---:|
| 🟨 Yellow (easiest) | 613 | 256 | 351.6 | 371.4 |
| 🟩 Green | 613 | 185 | 281.6 | 315.0 |
| 🟦 Blue | 613 | 120 | 212.2 | 249.2 |
| 🟪 Purple (hardest) | 613 | 73 | 186.8 | 217.8 |

78% of the concept model's gain over the final model comes from semantic and thematic groups, as intended. The gains are largest on the harder **blue and purple** groups: the model recovers about 3× as many purple groups as plain fastText similarity. Phrase completion shows the biggest relative jump from the knowledge sources: 17 groups for fastText vs 101 for the best model.

---

## 9. What we learned

**1. Check the simple baseline first.** Our first GNN lost to cosine similarity. Without that comparison, we'd have spent weeks tuning a model that couldn't beat zero parameters.

**2. Match the loss and the decoder to the output structure.** The answer is a partition, so we score partitions: exact decoding (+60 groups over greedy) and a CRF loss over all 2.6M partitions.

**3. Build in what you already know.** The residual scorer starts at the baseline and learns a correction. With 456 training puzzles, that was the difference between losing to cosine and beating it.

**4. Features beat architecture.** The untrained score went from 55 to 153 groups through better word similarity alone. A word-vector model from 2017 beat every modern sentence embedder we tried for single words.

**5. Use the puzzle's structure in the features too.** The "shared by 3–5 of the 16 words" rule turned a noisy phrase list into a precise signal.

**6. Message passing helps, but measure it with a matched control.** Removing word ↔ word message passing costs groups (−6.4 on validation). For concept nodes, the matched control showed that most of the gain came from the hyperedge readout. Without the control we would have credited the heterogeneous message passing.

**7. Validation lies, slowly.** Every round of decisions made on validation inflated it a little: by 30 groups at the first test, and by 4–5 points even on the fresh split. Freezing models, writing the plan before scoring, and scoring once kept us honest.

**8. Context depends on the puzzle.** The global word–concept graph failed and the per-puzzle graph succeeded, for the same reason that PUMP is a shoe on Tuesday and a gas pump on Wednesday.

---

## 10. Limitations and next steps

- **Pop culture is still out of reach.** Groups like NBA legends, car models and HBO shows need knowledge that offline sources (ConceptNet, Wiktionary, WordNet) don't have. A language model as a knowledge source would likely help most here.
- **The knowledge dumps postdate many fresh puzzles.** Our Wikipedia titles (Nov 2026) and Wiktionary extract can include entities that appeared after a puzzle was published. They contain no answers, but this is a possible source of optimism.
- **Small effects need more data.** The +16.4-group message-passing effect might be real; confirming it would take thousands more puzzles, or several more years of NYT boards.
- **Combine the two graph approaches:** learn concept embeddings on the global graph and use them as features for the per-puzzle concept nodes.

---

## Try it yourself

Everything is in one self-contained notebook, [`connections_gnn.ipynb`](connections_gnn.ipynb). It downloads the data and word resources, builds every feature, trains the final and concept-node models, and evaluates them. It needs about 4.6 GB of downloads and roughly 10 minutes per training seed on a CPU. It also rebuilds the fresh 613-puzzle split and checks it against our hash.

The repository has detailed write-ups of each round in [`results/`](results/), including exact commands, per-seed numbers and the full pre-registered plan for the fresh test ([`results/fresh_test.md`](results/fresh_test.md)).

And next time you're one away, remember: the model gets fooled by FELLOW too, at least until it looks at the whole board.

---

*Data: [tm21cy/NYT-Connections](https://huggingface.co/datasets/tm21cy/NYT-Connections) and [Eyefyre/NYT-Connections-Answers](https://github.com/Eyefyre/NYT-Connections-Answers). Word resources: fastText (Common Crawl), ConceptNet 5.7 and Numberbatch 19.08, WordNet, Wiktionary (via kaikki.org), English Wikipedia titles, CMUdict, and `all-mpnet-base-v2`. Built with PyTorch and PyTorch Geometric. NYT Connections is a game by The New York Times; this project is not affiliated with it.*
