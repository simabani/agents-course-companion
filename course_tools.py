"""
Tools for the course-companion smolagents agent.

Each @tool function becomes a tool the CodeAgent can call from generated code.
Docstrings matter: smolagents shows them to the LLM, so they must be precise.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from smolagents import tool, VisitWebpageTool

from knowledge import Knowledge, UNIT_LABELS, UNIT_ORDER, format_search_results

KNOWLEDGE = Knowledge()
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
PROGRESS_FILE = DATA_DIR / "progress.json"
NOTES_FILE = DATA_DIR / "notes.json"

VALID_STATUS = {"not_started", "in_progress", "completed"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _load(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return default
    return default


def _save(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _normalize_unit(unit: str) -> str:
    u = unit.strip().lower().replace(" ", "").replace("_", "-")
    u = re.sub(r"^bonus-?unit", "bonus-unit", u)
    u = re.sub(r"^unit(\d)$", r"unit\1", u)
    return u


# --------------------------------------------------------------------------- #
# Course knowledge tools
# --------------------------------------------------------------------------- #
@tool
def search_course(query: str, max_results: int = 5) -> str:
    """
    Search the official Hugging Face AI Agents Course content (all units, including
    bonus units) for sections relevant to a query. Returns ranked excerpts with the
    page slug and URL. Use this FIRST to locate material, then read_course_page for
    the full page. Great for concept questions, quiz preparation and finding examples.

    Args:
        query: Keywords or a natural-language question, e.g. "thought action observation cycle"
            or "how to create a smolagents tool".
        max_results: Number of sections to return (1-10, default 5).
    """
    max_results = max(1, min(int(max_results), 10))
    results = KNOWLEDGE.search(query, k=max_results)
    return format_search_results(results)


@tool
def read_course_page(page: str, offset: int = 0) -> str:
    """
    Read the full content of one course page as markdown (text and code, images omitted).
    Long pages are returned in windows of ~12000 characters; if truncated, call again
    with the next offset to continue reading.

    Args:
        page: A page slug like "unit1/tools" or "unit2/smolagents/code_agents", a full
            course URL, or a page title like "What are Tools?".
        offset: Character offset to start reading from (default 0). Use the value
            suggested in the truncation note to read the rest of a long page.
    """
    p = KNOWLEDGE.resolve_page(page)
    if p is None:
        slugs = ", ".join(list(KNOWLEDGE.pages)[:10])
        return (f"Page '{page}' not found. Use search_course to find the right slug, "
                f"or get_course_syllabus for the full page list. Examples: {slugs}")
    window = 12000
    offset = max(0, int(offset))
    body = p.markdown[offset:offset + window]
    header = f"# {p.title}\n({UNIT_LABELS.get(p.unit, p.unit)} | {p.url})\n\n"
    remaining = len(p.markdown) - (offset + window)
    footer = ""
    if remaining > 0:
        footer = (f"\n\n[TRUNCATED: {remaining} more characters. "
                  f"Call read_course_page(page='{p.slug}', offset={offset + window}) to continue.]")
    return header + body + footer


@tool
def get_course_syllabus() -> str:
    """
    Get the full course syllabus: every unit and page (with slugs for read_course_page),
    the certification rules, and the recommended study pace. Use for navigation,
    study planning, or "what should I learn next" questions.
    """
    overview = (
        "Hugging Face AI Agents Course — https://huggingface.co/learn/agents-course\n\n"
        "Main path:\n"
        "- Unit 0: Onboarding (account, Discord, syllabus)\n"
        "- Unit 1: Agent Fundamentals (LLMs, messages, tools, Thought-Action-Observation cycle, dummy agent library, first smolagents agent)\n"
        "- Unit 2: Frameworks — smolagents, LlamaIndex, LangGraph (hands-on)\n"
        "- Unit 3: Use Cases — agentic RAG (build a real-world application)\n"
        "- Unit 4: Final Assignment — build an agent for the GAIA benchmark, submit to the student leaderboard\n"
        "Bonus units: 1) fine-tuning for function-calling, 2) observability & evaluation, 3) Pokémon battle agents.\n\n"
        "Certification (free, no deadline):\n"
        "- Fundamentals certificate: complete Unit 1 quizzes.\n"
        "- Full certificate of completion: Unit 1 + one use-case assignment + the final challenge.\n\n"
        "Recommended pace: ~1 chapter per week, 3-4 hours/week.\n"
        "Prerequisites: basic Python and basic LLM knowledge.\n\n"
        "Complete page inventory (slug — title):"
    )
    return overview + KNOWLEDGE.inventory()


# --------------------------------------------------------------------------- #
# Progress tracking tools
# --------------------------------------------------------------------------- #
@tool
def update_progress(unit: str, status: str, quiz_score: str = "", note: str = "") -> str:
    """
    Record the student's progress on a course unit. Call this when the student says
    they started/finished a unit, or after a practice quiz session ends (pass the score).

    Args:
        unit: Unit identifier, e.g. "unit1", "unit2", "bonus-unit1". Sub-parts like
            "unit2/smolagents" are also accepted.
        status: One of "not_started", "in_progress", "completed".
        quiz_score: Optional quiz result like "4/5" (practice quizzes you ran together).
        note: Optional short note, e.g. the quiz topic or what the student struggled with.
    """
    unit = _normalize_unit(unit)
    status = status.strip().lower()
    if status not in VALID_STATUS:
        return f"Invalid status '{status}'. Use one of: {', '.join(sorted(VALID_STATUS))}."
    data = _load(PROGRESS_FILE, {"units": {}})
    entry = data["units"].setdefault(unit, {"status": "not_started", "quiz_scores": [], "notes": []})
    entry["status"] = status
    entry["updated"] = _now()
    if quiz_score:
        entry["quiz_scores"].append({"date": _now(), "score": quiz_score, "note": note})
    elif note:
        entry["notes"].append({"date": _now(), "note": note})
    _save(PROGRESS_FILE, data)
    msg = f"✅ Recorded: {unit} → {status}"
    if quiz_score:
        msg += f" (quiz: {quiz_score}" + (f", {note}" if note else "") + ")"
    return msg


@tool
def get_progress() -> str:
    """
    Get the student's recorded course progress: status per unit, practice-quiz scores,
    and a suggested next step. Use when asked about progress, what to do next, or
    before planning a study session.
    """
    data = _load(PROGRESS_FILE, {"units": {}})
    if not data["units"]:
        return ("No progress recorded yet. Suggest starting with Unit 0 (onboarding) then "
                "Unit 1 (fundamentals). Use update_progress as the student completes units.")
    lines = ["Recorded progress:"]
    for unit, entry in data["units"].items():
        label = UNIT_LABELS.get(unit, unit)
        line = f"- {label}: {entry['status']} (updated {entry.get('updated', '?')})"
        if entry.get("quiz_scores"):
            last = entry["quiz_scores"][-1]
            line += f" | last quiz: {last['score']}" + (f" on {last['note']}" if last.get("note") else "")
        lines.append(line)
    done = {u for u, e in data["units"].items() if e["status"] == "completed"}
    candidates = UNIT_ORDER[:5]
    if any(u in data["units"] for u in UNIT_ORDER[1:5]):  # already studying: don't nag about onboarding
        candidates = UNIT_ORDER[1:5]
    for unit in candidates:
        if unit not in done:
            intro = KNOWLEDGE.pages.get(f"{unit}/introduction")
            lines.append(f"\nSuggested next step: {UNIT_LABELS[unit]}" + (f" — {intro.url}" if intro else ""))
            break
    else:
        lines.append("\nAll main units completed — time for the final GAIA challenge and the bonus units! 🎉")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Study notes tools
# --------------------------------------------------------------------------- #
@tool
def save_study_note(topic: str, content: str) -> str:
    """
    Save a study note for the student (a summary, a tricky concept, a useful code
    snippet). Use when the student asks to remember/save something, or to store a
    concise recap after a tutoring session.

    Args:
        topic: Short topic label, e.g. "unit1 tools" or "ReAct cycle".
        content: The note content (markdown). Keep it concise and self-contained.
    """
    notes = _load(NOTES_FILE, [])
    notes.append({"date": _now(), "topic": topic.strip(), "content": content[:4000]})
    _save(NOTES_FILE, notes)
    return f"📝 Saved note '{topic}' ({len(notes)} notes total)."


@tool
def get_study_notes(topic: str = "") -> str:
    """
    Retrieve the student's saved study notes, optionally filtered by topic.

    Args:
        topic: Optional filter substring, e.g. "unit1". Empty string returns all notes.
    """
    notes = _load(NOTES_FILE, [])
    if topic:
        t = topic.lower()
        notes = [n for n in notes if t in n["topic"].lower() or t in n["content"].lower()]
    if not notes:
        return "No matching notes saved yet."
    out = []
    for n in notes[-10:]:
        content = n["content"][:800] + (" …" if len(n["content"]) > 800 else "")
        out.append(f"### {n['topic']} ({n['date']})\n{content}")
    return "\n\n".join(out)


# Web access for official library docs beyond the course (smolagents, LangGraph, ...)
visit_webpage = VisitWebpageTool(max_output_length=12000)

ALL_TOOLS = [
    search_course,
    read_course_page,
    get_course_syllabus,
    update_progress,
    get_progress,
    save_study_note,
    get_study_notes,
    visit_webpage,
]
