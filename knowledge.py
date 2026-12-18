"""
Knowledge layer for the HF AI Agents Course companion.

Loads the official course .mdx sources (github.com/huggingface/agents-course),
cleans them into readable markdown, chunks them by section, and provides a
lightweight BM25 search index — no embeddings or external services needed.
"""
from __future__ import annotations

import math
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR / "course-repo"
EN_DIR = REPO_DIR / "units" / "en"
REPO_URL = "https://github.com/huggingface/agents-course"
COURSE_URL = "https://huggingface.co/learn/agents-course"

UNIT_LABELS = {
    "unit0": "Unit 0 · Onboarding",
    "unit1": "Unit 1 · Agent Fundamentals",
    "unit2": "Unit 2 · Frameworks (smolagents, LlamaIndex, LangGraph)",
    "unit3": "Unit 3 · Use Cases (Agentic RAG)",
    "unit4": "Unit 4 · Final Assignment (GAIA benchmark)",
    "bonus-unit1": "Bonus Unit 1 · Fine-tuning for Function-calling",
    "bonus-unit2": "Bonus Unit 2 · Observability & Evaluation",
    "bonus-unit3": "Bonus Unit 3 · Agents in Games (Pokémon)",
    "communication": "Live sessions & Q&A",
}
UNIT_ORDER = list(UNIT_LABELS)


# --------------------------------------------------------------------------- #
# Loading & cleaning
# --------------------------------------------------------------------------- #
def ensure_repo() -> None:
    """Clone the course repo if it isn't present (e.g. fresh HF Space)."""
    if EN_DIR.exists():
        return
    subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)],
        check=True, capture_output=True, timeout=300,
    )


def clean_mdx(text: str) -> str:
    """Strip MDX/JSX machinery, keep the readable markdown + code."""
    # frontmatter
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            text = parts[2]
    text = re.sub(r"\{/\*.*?\*/\}", "", text, flags=re.S)          # MDX comments
    text = re.sub(r"^import\s+.*$", "", text, flags=re.M)           # JS imports
    text = re.sub(r"<(img|iframe|br|hr)\b[^>]*?/?>", "", text)      # void tags
    text = re.sub(r"<iframe\b.*?</iframe>", "", text, flags=re.S)
    text = re.sub(r"<[A-Z][A-Za-z0-9]*\b[^>]*?/>", "", text)        # <Component />
    text = re.sub(r"</?[A-Za-z][A-Za-z0-9]*\b[^>]*>", "", text)     # paired tags, keep inner text
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                # markdown images
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


@dataclass
class Page:
    slug: str            # e.g. "unit2/smolagents/code_agents"
    unit: str            # e.g. "unit2"
    title: str
    url: str
    markdown: str


@dataclass
class Chunk:
    page: Page
    section: str
    text: str
    tokens: list[str] = field(default_factory=list)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def chunk_page(page: Page) -> list[Chunk]:
    """Split a page on H2 headings; sub-split very long sections."""
    pieces = re.split(r"^(?=## )", page.markdown, flags=re.M)
    chunks: list[Chunk] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        first_line = piece.splitlines()[0]
        section = first_line.lstrip("# ").strip() if first_line.startswith("#") else page.title
        if len(piece) <= 3000:
            chunks.append(Chunk(page, section, piece))
        else:
            buf = ""
            for para in piece.split("\n\n"):
                if len(buf) + len(para) > 2200 and buf:
                    chunks.append(Chunk(page, section, buf.strip()))
                    buf = ""
                buf += para + "\n\n"
            if buf.strip():
                chunks.append(Chunk(page, section, buf.strip()))
    return chunks


# --------------------------------------------------------------------------- #
# BM25 index
# --------------------------------------------------------------------------- #
class Knowledge:
    def __init__(self) -> None:
        ensure_repo()
        self.pages: dict[str, Page] = {}
        self.chunks: list[Chunk] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._idf: dict[str, float] = {}
        self._avg_len = 0.0
        self._load()
        self._build_index()

    # -- loading -------------------------------------------------------------
    def _load(self) -> None:
        toc_titles: dict[str, str] = {}
        toc = EN_DIR / "_toctree.yml"
        if toc.exists():
            for group in yaml.safe_load(toc.read_text(encoding="utf-8")) or []:
                for sec in group.get("sections", []):
                    toc_titles[sec["local"]] = sec["title"]

        for path in sorted(EN_DIR.rglob("*.mdx")):
            slug = path.relative_to(EN_DIR).with_suffix("").as_posix()
            unit = slug.split("/")[0]
            raw = path.read_text(encoding="utf-8")
            md = clean_mdx(raw)
            title = toc_titles.get(slug)
            if not title:
                m = re.search(r"^#\s+(.+)$", md, flags=re.M)
                title = m.group(1).strip() if m else slug
            page = Page(slug, unit, title, f"{COURSE_URL}/{slug}", md)
            self.pages[slug] = page
            self.chunks.extend(chunk_page(page))

    # -- index ---------------------------------------------------------------
    def _build_index(self) -> None:
        total_len = 0
        for i, ch in enumerate(self.chunks):
            label = f"{ch.page.unit} {ch.page.slug} {ch.page.title} {ch.section}"
            ch.tokens = tokenize(label + " " + label + " " + ch.text)  # boost title/section/slug
            total_len += len(ch.tokens)
            tf: dict[str, int] = defaultdict(int)
            for t in ch.tokens:
                tf[t] += 1
            for term, freq in tf.items():
                self._postings[term].append((i, freq))
        n = len(self.chunks)
        self._avg_len = total_len / max(n, 1)
        for term, posting in self._postings.items():
            df = len(posting)
            self._idf[term] = math.log(1 + (n - df + 0.5) / (df + 0.5))

    # -- search --------------------------------------------------------------
    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        terms = tokenize(query)
        if not terms:
            return []
        scores: dict[int, float] = defaultdict(float)
        k1, b = 1.5, 0.75
        for term in set(terms):
            posting = self._postings.get(term)
            if not posting:
                continue
            idf = self._idf[term]
            for doc_id, tf in posting:
                dl = len(self.chunks[doc_id].tokens)
                scores[doc_id] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / self._avg_len))
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(self.chunks[i], s) for i, s in ranked]

    # -- page resolution -----------------------------------------------------
    def resolve_page(self, ref: str) -> Page | None:
        ref = ref.strip()
        m = re.search(r"agents-course/([^?#\s]+)", ref)
        if m:
            ref = m.group(1)
        ref = ref.strip("/").removesuffix(".mdx")
        if ref in self.pages:
            return self.pages[ref]
        low = ref.lower()
        best, best_score = None, 0
        for page in self.pages.values():
            score = 0
            if low == page.title.lower():
                score = 100
            elif low in page.title.lower():
                score = 60 + len(low)
            elif low in page.slug.lower():
                score = 40 + len(low)
            if score > best_score:
                best, best_score = page, score
        return best

    # -- inventory -----------------------------------------------------------
    def inventory(self) -> str:
        lines = []
        for unit in UNIT_ORDER:
            pages = [p for p in self.pages.values() if p.unit == unit]
            if not pages:
                continue
            lines.append(f"\n### {UNIT_LABELS[unit]}")
            for p in pages:
                lines.append(f"- `{p.slug}` — {p.title}")
        return "\n".join(lines)


def format_search_results(results: list[tuple[Chunk, float]], excerpt_chars: int = 1200) -> str:
    if not results:
        return "No matching course sections found. Try different keywords."
    out = []
    for rank, (ch, score) in enumerate(results, 1):
        excerpt = ch.text[:excerpt_chars]
        if len(ch.text) > excerpt_chars:
            excerpt += " …"
        out.append(
            f"[{rank}] {UNIT_LABELS.get(ch.page.unit, ch.page.unit)} › {ch.page.title} › {ch.section}\n"
            f"page: {ch.page.slug} | url: {ch.page.url}\n"
            f"{excerpt}\n"
        )
    return "\n---\n".join(out)
