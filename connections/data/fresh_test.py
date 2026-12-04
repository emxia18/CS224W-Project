"""Build a fresh test split from NYT Connections puzzles newer than the dataset.

The Hugging Face dataset (pull_data.py) ends on 2025-03-24, the last day of our
test split. This script takes every newer puzzle from the Eyefyre/NYT-Connections-
Answers archive (pinned to one commit, so the split is fixed), converts it to the
same format, drops malformed boards (e.g. the 2025-04-01 April Fools emoji board),
shuffles each board's words with the same seed as prepare_data.py, and writes
data/processed_fresh/ with train.json and val.json copied unchanged from
data/processed/ and the new puzzles as test.json.

Cache builders read train/val/test from --input-dir, so pointing them at
data/processed_fresh gives caches that cover the fresh words; see
results/fresh_test.md for the full procedure.

Run from the repository root: python -m connections.data.fresh_test
"""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil
from urllib.request import urlopen

from connections.paths import ROOT

COMMIT = "2814e14bf9718d475942580422aaab8f88243214"  # 2026-12-04T01:54Z
URL = f"https://raw.githubusercontent.com/Eyefyre/NYT-Connections-Answers/{COMMIT}/connections.json"
AFTER = "2025-03-24"  # last date in the Hugging Face dataset (end of our test split)


def convert(record):
    """Eyefyre record -> our raw format, or None if the board is malformed."""
    groups = record.get("answers")
    if not isinstance(groups, list) or len(groups) != 4:
        return None
    answers = []
    for group in groups:
        members = group.get("members") if isinstance(group, dict) else None
        if (not isinstance(members, list) or len(members) != 4
                or not all(isinstance(w, str) and w.strip() for w in members)):
            return None
        answers.append({"answerDescription": group.get("group", ""), "words": list(members)})
    words = [w for a in answers for w in a["words"]]
    if len(set(words)) != 16:
        return None
    date = datetime.strptime(record["date"], "%Y-%m-%d")
    return {"date": date.strftime("%Y/%m/%d"),
            "contest": f"NYT Connections {record.get('id')} - {date:%B %d, %Y}",
            "words": words, "answers": answers}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/eyefyre-connections.json",
                        help="Local copy of the archive; downloaded from the pinned commit if missing")
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed_fresh")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input.exists():
        args.input.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=60) as response:
            args.input.write_bytes(response.read())
    raw = args.input.read_bytes()
    print(f"{args.input} sha256 {hashlib.sha256(raw).hexdigest()}")

    old = [json.loads((args.source_dir / f"{s}.json").read_text()) for s in ("train", "val", "test")]
    old_dates = {r["date"] for split in old for r in split}
    old_boards = {frozenset(r["words"]) for split in old for r in split}
    records, dropped = [], []
    for record in json.loads(raw):
        if record["date"] <= AFTER:
            continue
        converted = convert(record)
        if converted is None:
            dropped.append(record["date"])
        else:
            records.append(converted)
    records.sort(key=lambda r: r["date"])
    dates = [r["date"] for r in records]
    if len(set(dates)) != len(dates) or old_dates & set(dates):
        raise ValueError("Duplicate puzzle dates")
    repeats = [r["date"] for r in records if frozenset(r["words"]) in old_boards]
    if repeats:
        raise ValueError(f"Boards identical to earlier puzzles: {repeats}")

    rng = random.Random(args.seed)
    for record in records:
        rng.shuffle(record["words"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        shutil.copyfile(args.source_dir / f"{split}.json", args.output_dir / f"{split}.json")
    (args.output_dir / "test.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    old_words = {w for split in old[:2] for r in split for w in r["words"]}
    fresh_words = Counter(w for r in records for w in r["words"])
    unseen = sum(c for w, c in fresh_words.items() if w not in old_words)
    print(f"Fresh test: {len(records)} puzzles, {records[0]['date']} to {records[-1]['date']}; "
          f"dropped malformed: {dropped or 'none'}")
    print(f"{unseen}/{sum(fresh_words.values())} word slots ({unseen / sum(fresh_words.values()):.1%}) "
          f"hold words never seen in train/val inputs")
    for split in ("train", "val", "test"):
        digest = hashlib.sha256((args.output_dir / f"{split}.json").read_bytes()).hexdigest()
        print(f"{args.output_dir / split}.json sha256 {digest}")


if __name__ == "__main__":
    main()
