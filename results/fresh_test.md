# Fresh test split (puzzles after the dataset) and the concept-node control

## Plan (written 2026-12-03, before any fresh-test result was computed)

**Why.** The original test split (98 puzzles, ending 2025-03-24) was used once,
for the frozen final model (152.4 groups). The development best, the concept-node
model (198.2 on validation), was never tested, and validation overstated the
final model by about 30 groups. Separately, the +8.0 concept-node gain could come
from message passing on the heterogeneous graph or simply from the rule "a
concept linked to all four words raises the quartet's score", which needs no GNN.

**Fresh test split.** All NYT puzzles from 2025-03-25 on, from the
Eyefyre/NYT-Connections-Answers archive pinned to commit `2814e14` (2026-12-04),
built by `python -m connections.data.fresh_test`. The archive agrees with the
Hugging Face dataset on 650 of the 652 shared puzzles (the other two differ in
spelling: RACECAR vs RACE CAR, and one swapped word). Dropped: the 2025-04-01
April Fools emoji board (malformed). Result: **613 puzzles (2,452 groups),
2025-03-25 to 2026-12-04**, about six times the old test split. 45% of the word
slots hold words never seen in train/validation inputs.

**Models, frozen before the fresh split is scored.** All retrained on this
machine (Linux x86-64, CPU, pinned environment), seeds 0–4, best validation epoch
per seed, exactly the documented commands (`scripts/train_fresh_models.sh`):

| Name | Configuration | Recorded validation (macOS) |
|---|---|---:|
| `final` | final model (`results/final_model.md`) | 184.6 |
| `base_cn` | final + ConceptNet similarity (`train_gnn.py`) | 190.2 |
| `concepts` | + concept nodes, 3–8 words (`hetero/train_concepts.py`) | 198.2 |
| `concepts_nomp` | same, `--no-concept-message-passing` (new control) | not run before |

**The new control.** `--no-concept-message-passing` scores each concept from its
own features only (source, number of puzzle words linked, rarity), skipping the
word → concept → word → concept passes. Parameters, initialization and
everything else are identical. It is the "rule" version: a concept of a given
type and rarity that links all four words adds a learned constant to the
quartet's score.

**Caches for the fresh words.** Every cache was rebuilt over
`data/processed_fresh` (train + validation + fresh test). For words the original
caches cover, the dense vectors are copied from them (`connections.data.overlay_caches`;
this only changes random vectors for out-of-vocabulary words and ~1e-7 float
noise), and concept rarity (IDF) is taken from the training cache by label.
Check: every frozen model must reproduce its recorded validation score with the
rebuilt caches before the fresh split is scored.

**Comparisons decided in advance** (paired bootstrap over fresh puzzles, seed-averaged):

1. `final` vs fastText cosine: does the final model's test gain replicate?
2. `final` vs its untrained weighted score: does training add anything?
3. `concepts` vs `final`, and `concepts` vs `base_cn`: does the development best hold up?
4. **`concepts` vs `concepts_nomp`: is the concept gain due to message passing?**
   Reading: if the control is within a CI that includes zero and is close in
   point estimate, the graph is not doing the work; if `concepts` is clearly
   ahead (CI excluding zero), that is evidence for heterogeneous message passing.
5. `concepts_nomp` vs `base_cn`: how much the rule alone adds.
6. `base_cn` vs `final` (ConceptNet similarity), and `concepts` vs its untrained
   weighted score (what training adds to the development best).

Also reported: per seed, 5-seed ensembles, and breakdowns by category type and
difficulty color. No model, setting or checkpoint is changed after the fresh
split is scored; it is scored once (`connections.evaluation.fresh_test` refuses
to overwrite its output).

## Results (fresh split scored once, 2026-12-04)

**Validation reproduction on this machine.** Retrained runs land within seed
noise of the recorded macOS runs (dense caches differ in the last float bits
across platforms; every sparse cache and every raw download matched the manifest
hashes, and every untrained score matched exactly: 153 and 148 groups).

| Model (validation, seeds 0–4) | Recorded (macOS) | This machine | Per seed |
|---|---:|---:|---|
| `final` | 184.6 ± 2.7 | 184.0 ± 3.4 | 182, 189, 184, 185, 180 |
| `base_cn` | 190.2 ± 2.3 | 190.8 ± 3.1 | 191, 190, 193, 186, 194 |
| `concepts` | 198.2 ± 2.5 | 199.8 ± 5.1 | 198, 201, 207, 193, 200 |
| `concepts_nomp` (new) | — | 195.8 ± 4.0 | 196, 193, 201, 198, 191 |

On validation the control is inconclusive: `concepts` − `concepts_nomp` = +4.0
groups [−6.4, +15.0]. All 20 checkpoints reproduced their validation scores
exactly with the rebuilt fresh caches before the fresh split was scored.

**Fresh test: 613 puzzles, 2,452 groups** (`runs/fresh/results.json`, log in
`runs/fresh/results.log`).

| Model (fresh test) | Groups / 2,452 | Accuracy | Solved / 613 | Per seed |
|---|---:|---:|---:|---|
| fastText cosine, no training | 634 | 25.9% | 46 | — |
| Final model's sources, no training (weights fit on train) | 868 | 35.4% | 98 | — |
| + ConceptNet, no training | 913 | 37.2% | 107 | — |
| **Final model**, mean of 5 seeds | 1032.2 ± 13.7 | 42.1% | 137.2 | 1022, 1054, 1027, 1037, 1021 |
| Final + ConceptNet (`base_cn`) | 1089.8 ± 14.8 | 44.4% | 150.2 | 1103, 1078, 1093, 1071, 1104 |
| Concept nodes, **no message passing** (`concepts_nomp`) | 1137.0 ± 23.2 | 46.4% | 161.4 | 1133, 1140, 1168, 1103, 1141 |
| **Concept nodes** (`concepts`, development best) | **1153.4 ± 22.0** | **47.0%** | **164.4** | 1140, 1183, 1161, 1125, 1158 |

5-seed score ensembles: final 1036, base_cn 1099, concepts_nomp 1144, concepts 1149.

Paired bootstrap over the 613 puzzles (10,000 resamples, seed-averaged):

| Comparison (decided in advance) | Δ groups | 95% CI | Puzzles better / worse |
|---|---:|---|---:|
| 1. final − fastText cosine | +398.2 | [+335.6, +460.6] | 284 / 69 |
| 2. final − its untrained score | +164.2 | [+120.8, +208.8] | 160 / 60 |
| 3. concepts − final | +121.2 | [+81.2, +161.8] | 197 / 106 |
| 3. concepts − base_cn | +63.6 | [+29.6, +98.8] | 175 / 128 |
| **4. concepts − concepts_nomp (message passing)** | **+16.4** | **[−11.6, +45.6]** | 165 / 141 |
| 5. concepts_nomp − base_cn (the rule alone) | +47.2 | [+15.2, +78.4] | 155 / 112 |
| 6. base_cn − final (ConceptNet similarity) | +57.6 | [+27.8, +87.2] | 124 / 76 |
| 6. concepts − its untrained score | +240.4 | [+191.4, +290.2] | 257 / 95 |

**Reading the results.**

- **The final model generalizes, and the old test number holds.** 42.1% on 613
  fresh puzzles, vs 38.9% on the old 98-puzzle test and 47.0% on validation.
  The fresh puzzles are not easier for the baseline (fastText cosine 25.9% vs
  28.6% on the old test).
- **Training clearly helps on the larger test.** On the old test, training
  added +13.4 groups (3.4 points) over the untrained weighted score, with a CI
  that just included zero. Here it adds +164 groups (6.7 points), CI clear of
  zero. The knowledge sources without training add 9.5 points over fastText
  cosine. Both contribute, with the sources the larger part.
- **The development best holds up.** Concept nodes beat the final model by +121
  groups (4.9 points) and their own base by +64 (2.6 points), both CIs clear of
  zero. Validation (198–200) still overstates it (47.0% fresh vs 51.0% validation).
- **The concept gain is mostly not message passing.** Of the +63.6 groups that
  concept nodes add over `base_cn`, the no-message-passing control already gets
  +47.2 (CI clear of zero). Message passing adds the remaining +16.4, a CI that
  includes zero. By the reading fixed in advance, **we cannot attribute the gain
  to heterogeneous message passing**. What works is the group-level readout: a
  learned score per concept node from its type, word count and rarity, added to
  every quartet the concept covers completely. That is a hyperedge (word-set)
  feature on the puzzle graph, but it needs no word ↔ concept propagation. The
  point estimate favors message passing (it beats the control on 4 of 5 paired
  seeds: +7, +43, −7, +22, +17), so a small effect is possible. This test cannot detect an effect of that size.
- **Where the gains are** (seed means; types from the rule-based tags in
  `analyze_failures.py`, with synonyms and thematic merged because synonym tags
  exist only for validation):

| Category type (fresh) | Groups | fastText cosine | final | base_cn | concepts_nomp | concepts |
|---|---:|---:|---:|---:|---:|---:|
| Semantic or thematic | 1,975 | 594 | 880.6 | 926.4 | 964.2 | 975.0 |
| Phrase completion | 205 | 17 | 85.2 | 90.4 | 99.8 | 101.4 |
| Spelling / transformation | 221 | 19 | 48.8 | 53.4 | 54.2 | 56.8 |
| Sound / pronunciation | 51 | 4 | 17.6 | 19.6 | 18.8 | 20.2 |

| Difficulty (listed position) | Groups | fastText cosine | final | base_cn | concepts_nomp | concepts |
|---|---:|---:|---:|---:|---:|---:|
| Yellow | 613 | 256 | 351.6 | 361.2 | 371.6 | 371.4 |
| Green | 613 | 185 | 281.6 | 304.2 | 308.0 | 315.0 |
| Blue | 613 | 120 | 212.2 | 225.6 | 241.6 | 249.2 |
| Purple | 613 | 73 | 186.8 | 198.8 | 215.8 | 217.8 |

  The semantic/thematic gains hold up on fresh puzzles: 78% of the concept
  model's gain over the final model (+94.4 of +121.2 groups) is in that class.
  The concept nodes help most on the harder blue and purple groups.

## How to reproduce

From the repository root, after the inputs of `results/final_model.md` and
`results/thematic_and_hetero.md` exist in `data/` (all hashes in
`reproduction_manifest.json` should print OK, except dense float caches built
on another platform).

```sh
# 1. Train the four configurations, 5 seeds each (20 single-threaded processes;
#    about 35 minutes on a 96-core machine)
scripts/train_fresh_models.sh

# 2. Fresh split -> data/processed_fresh/ (train/val copied, test = 613 fresh puzzles)
python -m connections.data.fresh_test
#   expected test.json sha256 f7c75d69cba0d56d45c9555ea8c54261615988fdc6691f0b253c2e38471e0253
#   archive sha256 2ffb5a47442a0bc2b33778153df2710518e7d179b94d757aee3864074f42d1b1

# 3. Caches over the fresh vocabulary, then copy the original vectors for shared words
F=data/embeddings-fresh; V=data/vectors; I="--input-dir data/processed_fresh"
python -m connections.embeddings.embed_static $I --vectors $V/crawl-300d-2M.vec --name fasttext-crawl --output-dir $F/fasttext-crawl
python -m connections.embeddings.embed_static $I --vectors $V/numberbatch-en-19.08.txt --name numberbatch-en-19.08 --phrase-joiner _ --output-dir $F/numberbatch
python -m connections.features.build_phrase_cache $I --vectors $V/numberbatch-en-19.08.txt --output-dir $F/phrases/numberbatch-open
python -m connections.features.build_phrase_cache $I --format lines --vectors $V/enwiki-latest-all-titles-in-ns0.gz --output-dir $F/phrases/wikipedia
python -m connections.features.build_neighbor_cache $I --source conceptnet --path $V/conceptnet-assertions-5.7.0.csv.gz --output-dir $F/neighbors/conceptnet
python -m connections.features.build_neighbor_cache $I --source wiktionary --path $V/kaikki.org-dictionary-English.jsonl.gz --output-dir $F/neighbors/wiktionary
python -m connections.embeddings.build_sense_cache $I --source wordnet --device cpu --output-dir $F/senses/wordnet-mpnet
python -m connections.embeddings.build_homophone_cache $I --include-test --output-dir $F/homophones-test
python -m connections.data.overlay_caches --original data/embeddings --rebuilt $F

# 4. Score the fresh split (once; refuses to overwrite its output)
python -m connections.evaluation.fresh_test --confirm-fresh-test \
  --group final='runs/next/wordplay_wiki_seed?' --group base_cn='runs/hetero/base_cn_seed?' \
  --group concepts='runs/hetero/concepts3_seed?' --group concepts_nomp='runs/hetero/concepts3_nomp_seed?' \
  --compare final:final.cosine --compare final:final.untrained --compare concepts:final --compare concepts:base_cn \
  --compare concepts:concepts_nomp --compare concepts_nomp:base_cn --compare base_cn:final \
  --compare concepts:concepts.untrained --output runs/fresh/results.json
```

## Caveats

- **Environment.** Linux x86-64, CPU, pinned `requirements-reproduce.txt`
  (Python 3.11.3, torch 2.15.0). The WordNet sense, MPNet and homophone caches
  were encoded on CPU, not the Apple GPU.
- **Source.** The fresh puzzles come from a community archive, not from NYT or
  the Hugging Face dataset. It matches the dataset on 650 of 652 shared puzzles.
  Answer descriptions are used only for the breakdown.
- **Knowledge-source dates.** The Wikipedia title dump (2026-11-01) and the
  Wiktionary extract (downloaded 2026-11-24) postdate most fresh puzzles, as
  they postdated the old test split. They contain no puzzle answers, but recent
  pop-culture entities can appear in both. ConceptNet, Numberbatch and fastText
  are from 2019 or earlier.
- **Multiple comparisons.** Eight comparisons with uncorrected 95% CIs. The
  main conclusions (1–3 and 5) have CIs far from zero.
- **Not re-tested here:** the word-graph message-passing control (`--graph
  none`, −6.4 groups on validation) was not part of this evaluation.
