"""Pure-stdlib helpers shared by every stage of the pipeline.

Deliberately dependency-free so it works anywhere (Colab, local, CI).
"""

from __future__ import annotations

import html
import json
import random
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ---------------------------------------------------------------- regexes ----
HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTISPACE_RE = re.compile(r"[ \t\u00a0]{2,}")
MULTINEWLINE_RE = re.compile(r"\n{3,}")
URL_RE = re.compile(r"https?://\S+")

PERSIAN_BLOCK_RE = re.compile(r"[\u0600-\u06FF]")
TOKEN_RE = re.compile(r"[\u0600-\u06FF\u200c]+|\w+")


# ------------------------------------------------------- text cleaning ----
def clean_persian_text(text: str) -> str:
    """Light, lossless-ish normalization for Persian/Arabic-script text.

    - HTML entities & tags removal
    - Arabic yeh/kaf -> Persian yeh/kaf
    - removes control chars (BOM, ZWJ...) but KEEPS ZWNJ (U+200C) which is
      legitimate in Persian typography
    - collapses repeated whitespace
    """
    if text is None:
        return ""
    text = html.unescape(str(text))
    # NFKC: converts Arabic presentation forms (ﻲ/ﻙ…) to their base letters
    text = unicodedata.normalize("NFKC", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = text.replace("\u064a", "\u06cc")  # Arabic yeh -> Persian yeh
    text = text.replace("\u0643", "\u06a9")  # Arabic kaf -> Persian kaf
    # remove control / zero-width chars except ZWNJ (U+200C)
    for ch in ("\ufeff", "\u200b", "\u200d", "\u200e", "\u200f", "\u0640"):
        text = text.replace(ch, "")
    text = MULTISPACE_RE.sub(" ", text)
    text = MULTINEWLINE_RE.sub("\n\n", text)
    return text.strip()


def persian_ratio(text: str) -> float:
    """Share of Persian-block characters among all *letter* characters."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    persian = [c for c in letters if PERSIAN_BLOCK_RE.match(c)]
    return len(persian) / len(letters)


def is_mostly_persian(text: str, threshold: float = 0.70) -> bool:
    return persian_ratio(text) >= threshold


def strip_think(text: str) -> str:
    """Remove Qwen thinking blocks (`<think>...</think>`) from outputs."""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)  # unterminated
    return text.strip()


# ------------------------------------------------------- format helpers ----
def verse_answer_to_text(answer: str) -> str:
    """persian-poetry-qa stores hemistichs TAB-separated; make it readable."""
    lines = [seg.strip() for seg in str(answer).split("\t") if seg.strip()]
    return "\n".join(lines)


POETRY_QA_PROMPT_TEMPLATES = [
    "یک نمونه از شعر {poet}",
    "یک بیت از شعرهای {poet} بگو",
    "از اشعار {poet} یک نمونه بنویس",
]

POEM_PROMPT_TEMPLATES = [
    "یک شعر از {poet} برایم بخوان",
    "می‌خواهم یک شعر از {poet} بشنوم",
    "یک شعر کلاسیک از {poet} برایم بگو",
]

BOOK_PROMPT_TEMPLATES = [
    "درباره کتاب «{title}» توضیح بده",
    "درباره کتاب «{title}» چه می‌دانی؟",
    "معرفی کوتاهی از کتاب «{title}» بنویس",
]

# Poetry-QA questions look like: "یک نمونه از شعر صائب تبریزی"
POET_NAME_RE = re.compile(r"شعر\s+(.+)$")


def rotate_template(templates: List[str], idx: int, **kwargs) -> str:
    return templates[idx % len(templates)].format(**kwargs)


# ------------------------------------------------------- SFT formatting ----
def make_chat_example(user: str, assistant: str, source: str) -> Optional[Dict[str, Any]]:
    """Build one chat-format SFT record, or None if quality filters fail."""
    user = clean_persian_text(user)
    assistant = clean_persian_text(assistant)
    if len(user) < 5 or len(assistant) < 10:
        return None
    if len(assistant) > 4000:
        assistant = assistant[:4000]
    if not is_mostly_persian(user + " " + assistant, threshold=0.55):
        return None
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "source": source,
    }


def normalize_example(obj: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Convert heterogeneous SFT formats to a (user, assistant) pair.

    Supported shapes:
      * alpaca:   {instruction, input?, output}
      * plain:    {prompt, completion} | {question, answer}
      * messages: {messages: [{role, content}, ...]}
      * sharegpt: {conversations: [{from, value}, ...]}
    Returns None when the record cannot be parsed.
    """
    if not isinstance(obj, dict):
        return None

    # alpaca
    if "instruction" in obj and "output" in obj:
        user = str(obj["instruction"]).strip()
        inp = str(obj.get("input") or "").strip()
        if inp:
            user = f"{user}\n\n{inp}"
        return user, str(obj["output"]).strip()

    # prompt/completion or question/answer
    for qk, ak in (("prompt", "completion"), ("question", "answer")):
        if qk in obj and ak in obj:
            return str(obj[qk]).strip(), str(obj[ak]).strip()

    # messages (chat format)
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        return messages_to_pair(msgs)

    # sharegpt / orca style
    convs = obj.get("conversations")
    if isinstance(convs, list) and convs:
        mapped = []
        for turn in convs:
            frm = str(turn.get("from") or turn.get("role") or "").lower()
            role = {"human": "user", "user": "user", "gpt": "assistant",
                    "assistant": "assistant", "system": "system",
                    "chatglm": "assistant", "bing": "user"}.get(frm)
            if role is None:
                return None
            mapped.append({"role": role, "content": str(turn.get("value") or turn.get("content") or "")})
        return messages_to_pair(mapped)

    return None


def messages_to_pair(msgs: List[Dict[str, str]]) -> Optional[Tuple[str, str]]:
    """Extract (first user turn, first assistant reply) from a chat thread."""
    user = next((m["content"] for m in msgs if m.get("role") == "user"), None)
    assistant = next((m["content"] for m in msgs if m.get("role") == "assistant"), None)
    if user and assistant:
        return str(user).strip(), str(assistant).strip()
    return None


# ---------------------------------------------------------------- eval ----
def distinct_n(text: str, n: int = 2) -> float:
    tokens = [t.lower() for t in TOKEN_RE.findall(str(text))]
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


def repetition_ratio(text: str) -> float:
    tokens = [t.lower() for t in TOKEN_RE.findall(str(text))]
    if not tokens:
        return 0.0
    return 1.0 - len(set(tokens)) / len(tokens)


# -------------------------------------------------------------- jsonl ----
def read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def dedup_shuffle(records: List[Dict[str, Any]], seed: int = 42
                  ) -> Tuple[List[Dict[str, Any]], int]:
    """Exact-dedup on (user, assistant) then shuffle. Returns (records, n_dropped)."""
    seen, out = set(), []
    for rec in records:
        key = (rec["messages"][0]["content"], rec["messages"][1]["content"])
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    dropped = len(records) - len(out)
    random.Random(seed).shuffle(out)
    return out, dropped


def truncate_at_line(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    nl = cut.rfind("\n")
    if nl > max_chars // 2:
        cut = cut[:nl]
    return cut.rstrip() + "\n…"
