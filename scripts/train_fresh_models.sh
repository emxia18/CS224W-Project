#!/bin/bash
# Retrain the four configurations of results/fresh_test.md (5 seeds each, 20 processes).
cd "$(dirname "$0")/.."; export PATH=$PWD/.venv/bin:$PATH
E=data/embeddings
COMMON="--orthographic-features --homophone-features --similarity wn=max:$E/senses/wordnet-mpnet --similarity nb=cos:$E/numberbatch --similarity pc=phrase:$E/phrases/numberbatch-open --similarity pw=phrase:$E/phrases/wikipedia"
GNN="--embedding-dir $E/fasttext-crawl --pairwise-features --residual --loss crf --device cpu --threads 1 --hidden 128 --dropout 0.1 --lr 0.001 --weight-decay 0.0001 --epochs 8 --patience 8 --curriculum none --diagnostic-puzzles 0 --selection-metric groups"
CONCEPTS="--similarity cn=phrase:$E/neighbors/conceptnet --concept pc=$E/phrases/numberbatch-open --concept pw=$E/phrases/wikipedia --concept cn=$E/neighbors/conceptnet --concept wc=$E/neighbors/wiktionary --concept-min 3"
mkdir -p runs/next runs/hetero
for s in 0 1 2 3 4; do
  python -m connections.model.train_gnn $GNN $COMMON --seed $s --output-dir runs/next/wordplay_wiki_seed$s > runs/next/wordplay_wiki_seed$s.log 2>&1 &
  python -m connections.model.train_gnn $GNN $COMMON --similarity cn=phrase:$E/neighbors/conceptnet --seed $s --output-dir runs/hetero/base_cn_seed$s > runs/hetero/base_cn_seed$s.log 2>&1 &
  python -m connections.hetero.train_concepts $COMMON $CONCEPTS --seed $s --output-dir runs/hetero/concepts3_seed$s > runs/hetero/concepts3_seed$s.log 2>&1 &
  python -m connections.hetero.train_concepts $COMMON $CONCEPTS --no-concept-message-passing --seed $s --output-dir runs/hetero/concepts3_nomp_seed$s > runs/hetero/concepts3_nomp_seed$s.log 2>&1 &
done
wait
