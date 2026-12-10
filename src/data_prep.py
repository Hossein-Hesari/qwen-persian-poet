#!/usr/bin/env python3
"""Build the Persian SFT dataset from all 4 sources.

Sources
-------
1. kakooch/persian-poetry-qa            (HF, 1.37M QA rows, GPL-2.0)
2. mohammadreza-mohammadi94/Persian-Poem-Dataset (GitHub, .txt per poem, CC BY 4.0)
3. masoudmarandi/persian-datasets collection (HF, curated subset)
4. saeedtqp/persian-books-dataset       (Kaggle, 16k Taaghche books)

Output
------
  <output-dir>/train.jsonl   {"messages":[...], "source": "..."}
  <output-dir>/val.jsonl
  <output-dir>/stats.json

Usage
-----
  python src/data_prep.py --output-dir data/processed
  python src/data_prep.py --poetry-qa-max 5000 --books-max 2000   # quick run
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import SAMPLING  # noqa: E402
from src.utils import (  # noqa: E402
    POETRY_QA_PROMPT_TEMPLATES,
    POEM_PROMPT_TEMPLATES,
    BOOK_PROMPT_TEMPLATES,
    dedup_shuffle,
    make_chat_example,
    normalize_example,
    rotate_template,
    truncate_at_line,
    verse_answer_to_text,
    write_jsonl,
)

POEM_REPO_URL = "https://github.com/mohammadreza-mohammadi94/Persian-Poem-Dataset.git"
KAGGLE_DATASET = "saeedtqp/persian-books-dataset"


# -----------------------------------------------------------------------
# 1) kakooch/persian-poetry-qa  (streaming — dataset has 1.37M rows)
# -----------------------------------------------------------------------
def load_poetry_qa(max_samples: int, seed: int) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    print(f"[poetry-qa] streaming up to {max_samples} rows ...")
    ds = load_dataset("kakooch/persian-poetry-qa", split="train", streaming=True)
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    seen_questions = set()
    for i, row in enumerate(ds):
        if i >= max_samples * 3 or len(out) >= max_samples:
            break
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        if not q or not a:
            continue
        # vary prompt phrasing to reduce prompt-template overfitting
        m = re.search(r"شعر\s+(.+)$", q)
        if not m:
            continue
        poet = m.group(1).strip()
        prompt = rotate_template(POETRY_QA_PROMPT_TEMPLATES, rng.randrange(999), poet=poet)
        if prompt in seen_questions:
            continue
        rec = make_chat_example(prompt, verse_answer_to_text(a), source="persian-poetry-qa")
        if rec:
            seen_questions.add(prompt)
            out.append(rec)
        if i % 20_000 == 0 and i:
            print(f"[poetry-qa] scanned {i} rows, kept {len(out)}")
    print(f"[poetry-qa] done: {len(out)} examples")
    return out


# -----------------------------------------------------------------------
# 2) GitHub Persian-Poem-Dataset  (poet folders, one .txt per poem)
# -----------------------------------------------------------------------
def load_github_poems(max_samples: int, seed: int, clone_dir: str = "data/raw/Persian-Poem-Dataset"
                      ) -> List[Dict[str, Any]]:
    print(f"[poems] cloning {POEM_REPO_URL} ...")
    if not os.path.isdir(clone_dir):
        os.makedirs(os.path.dirname(clone_dir), exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", POEM_REPO_URL, clone_dir],
                       check=True, capture_output=True)
    rng = random.Random(seed)
    poems: List[Tuple[str, str]] = []  # (poet, text)
    for path in sorted(glob.glob(os.path.join(clone_dir, "**", "*.txt"), recursive=True)):
        rel = os.path.relpath(path, clone_dir)
        poet = os.path.basename(os.path.dirname(path))
        poet = poet.replace("_", " ").strip()
        if not poet or poet in (".", ""):
            poet = "شاعر ناشناس"
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
        except OSError:
            continue
        if 50 <= len(text) <= 1500:
            poems.append((poet, text.strip()))
    if not poems:
        print("[poems] no .txt files found — repository layout may have changed")
        return []
    rng.shuffle(poems)
    poems = poems[:max_samples]
    out = []
    for idx, (poet, text) in enumerate(poems):
        prompt = rotate_template(POEM_PROMPT_TEMPLATES, rng.randrange(999), poet=poet)
        rec = make_chat_example(prompt, truncate_at_line(text, 1200),
                                source="persian-poems-github")
        if rec:
            out.append(rec)
    print(f"[poems] done: {len(out)} examples from {len(set(p for p, _ in poems))} poets")
    return out


# -----------------------------------------------------------------------
# 3) masoudmarandi "Persian Datasets" collection (curated subset)
# -----------------------------------------------------------------------
def load_collection(max_per_source: Dict[str, int], seed: int) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    out: List[Dict[str, Any]] = []
    for repo_id, cap in max_per_source.items():
        print(f"[collection] {repo_id} (cap={cap}) ...")
        try:
            ds = load_dataset(repo_id, split="train", streaming=True)
            kept, scanned = 0, 0
            for row in ds:
                scanned += 1
                if kept >= cap or scanned >= cap * 5:
                    break
                pair = normalize_example(row)
                if not pair:
                    continue
                rec = make_chat_example(pair[0], pair[1], source=repo_id)
                if rec:
                    out.append(rec)
                    kept += 1
            print(f"[collection] {repo_id}: kept {kept}/{scanned}")
        except Exception as exc:  # noqa: BLE001
            print(f"[collection] {repo_id} FAILED ({type(exc).__name__}: {exc}) — skipping")
    return out


# -----------------------------------------------------------------------
# 4) Kaggle PersianBooks dataset
# -----------------------------------------------------------------------
def load_kaggle_books(max_samples: int, seed: int) -> List[Dict[str, Any]]:
    print(f"[books] downloading Kaggle dataset {KAGGLE_DATASET} via kagglehub ...")
    try:
        import kagglehub
    except ImportError as exc:
        print(f"[books] kagglehub not installed ({exc}) — run: pip install kagglehub")
        return []
    path = kagglehub.dataset_download(KAGGLE_DATASET)
    csvs = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
    if not csvs:
        print(f"[books] no CSV found under {path}")
        return []
    import pandas as pd

    print(f"[books] reading {csvs[0]}")
    df = pd.read_csv(csvs[0])
    # Expected fields (Taaghche 2020 dump): book_id, title, description, ...
    cols = {c.lower(): c for c in df.columns}
    title_col = cols.get("title") or cols.get("book_name") or cols.get("نام")
    desc_col = cols.get("description") or cols.get("desc") or cols.get("توضیحات")
    if not title_col or not desc_col:
        print(f"[books] unexpected columns: {list(df.columns)} — skipping")
        return []
    rng = random.Random(seed)
    rows = df[[title_col, desc_col]].dropna()
    rows = rows.sample(frac=1.0, random_state=seed).head(max_samples * 2)
    out = []
    for _, r in rows.iterrows():
        title, desc = str(r[title_col]).strip(), str(r[desc_col]).strip()
        if len(desc) < 40:
            continue
        prompt = rotate_template(BOOK_PROMPT_TEMPLATES, rng.randrange(999), title=title)
        rec = make_chat_example(prompt, truncate_at_line(desc, 900),
                                source="persian-books-kaggle")
        if rec:
            out.append(rec)
        if len(out) >= max_samples:
            break
    print(f"[books] done: {len(out)} examples")
    return out


# -----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Build Persian SFT dataset")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=SAMPLING["seed"])
    parser.add_argument("--val-ratio", type=float, default=SAMPLING["val_ratio"])
    parser.add_argument("--poetry-qa-max", type=int, default=SAMPLING["persian_poetry_qa_max"])
    parser.add_argument("--poems-max", type=int, default=SAMPLING["persian_poems_github_max"])
    parser.add_argument("--books-max", type=int, default=SAMPLING["persian_books_kaggle_max"])
    parser.add_argument("--collection-max-per-source", type=int, default=None,
                        help="override every cap of the collection subset")
    parser.add_argument("--skip", nargs="*", default=[],
                        choices=["poetry-qa", "poems", "collection", "books"],
                        help="skip some sources")
    args = parser.parse_args()

    records: List[Dict[str, Any]] = []

    if "poetry-qa" not in args.skip:
        records += load_poetry_qa(args.poetry_qa_max, args.seed)
    if "poems" not in args.skip:
        records += load_github_poems(args.poems_max, args.seed)
    if "collection" not in args.skip:
        caps = dict(SAMPLING["collection"])
        if args.collection_max_per_source:
            caps = {k: args.collection_max_per_source for k in caps}
        records += load_collection(caps, args.seed)
    if "books" not in args.skip:
        records += load_kaggle_books(args.books_max, args.seed)

    if not records:
        print("No data collected — check network access and source availability.")
        return

    records, n_dropped = dedup_shuffle(records, seed=args.seed)
    n_val = max(200, int(len(records) * args.val_ratio))
    val, train = records[:n_val], records[n_val:]

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "train.jsonl")
    val_path = os.path.join(args.output_dir, "val.jsonl")
    stats_path = os.path.join(args.output_dir, "stats.json")
    write_jsonl(train_path, train)
    write_jsonl(val_path, val)

    counts = Counter(r["source"] for r in records)
    stats = {
        "total": len(records),
        "train": len(train),
        "val": len(val),
        "duplicates_removed": n_dropped,
        "per_source": dict(counts),
    }
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print("=" * 60)
    print(f"TOTAL examples : {len(records)}  (train={len(train)}, val={len(val)})")
    print(f"duplicates     : {n_dropped} removed")
    for src, cnt in counts.most_common():
        print(f"  - {src:<40} {cnt:>7}")
    print(f"saved -> {train_path}, {val_path}, {stats_path}")


if __name__ == "__main__":
    main()
