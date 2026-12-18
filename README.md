# 🤗 AI Agents Course Companion

A personal **study-companion agent** for the [Hugging Face AI Agents Course](https://huggingface.co/learn/agents-course),
built with the course's own library — **smolagents** — and a **Gradio** chat UI.

It's meta by design: you learn how agents work by using (and reading the code of) a real one.

## What it does

| Role | What you can say |
|---|---|
| 📖 **Tutor** | "Explain the Thought–Action–Observation cycle" — answers are grounded in the actual course pages, with links |
| 🎯 **Quizmaster** | "Quiz me on Unit 1: Tools, 5 questions one at a time" — asks, waits, grades, explains, records your score |
| 🧑‍💻 **Code coach** | "Help me write a smolagents tool that…" — follows the patterns taught in Unit 2 |
| 📊 **Progress tracker** | "I finished Unit 1, what's next?" — persists status + quiz scores in `data/progress.json` |
| 📝 **Note keeper** | "Save a recap of ReAct to my notes" — persisted in `data/notes.json` |

Without an HF token it runs in **preview mode**: retrieval over the real course content (still useful!).
Add a token to unlock the full agent.

## Architecture

```
Gradio ChatInterface (streams agent steps + final answer)
        │
smolagents CodeAgent ── InferenceClientModel (HF Inference Providers)
        │
        ├── search_course        BM25 search over all course .mdx sources (local, instant)
        ├── read_course_page     full page content, windowed for long pages
        ├── get_course_syllabus  units, pages, certification rules, pace
        ├── update_progress / get_progress      → data/progress.json
        ├── save_study_note / get_study_notes   → data/notes.json
        └── visit_webpage        official docs beyond the course (smolagents, LangGraph…)
```

- `knowledge.py` — loads `course-repo/units/en/*.mdx` (auto-clones on first run if missing),
  cleans MDX → markdown, chunks by section, builds a BM25 index. No embeddings needed.
- `course_tools.py` — the `@tool` definitions the CodeAgent calls.
- `app.py` — agent factory, tutoring/quiz instructions, streaming chat callback, Gradio UI.

## Quickstart (local)

```bash
cd course-companion
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then paste your HF token into .env
python app.py                 # → http://localhost:7860
```

**Token:** create one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
with the **"Make calls to Inference Providers"** permission. The free tier includes monthly
inference credits — plenty for studying. You can also paste the token in the UI under
⚙️ Settings instead of using `.env`.

**Model:** defaults to `Qwen/Qwen2.5-Coder-32B-Instruct` (the course's workhorse). Switch in
⚙️ Settings — any model served by Inference Providers works, including custom IDs.

## Refresh the course content

The agent's knowledge is a snapshot of the official repo. To update it:

```bash
cd course-repo && git pull
```

## Deploy as a Hugging Face Space (optional)

1. Create a **Gradio** Space (SDK: Gradio, hardware: CPU basic is fine).
2. Push this folder's files (`app.py`, `course_tools.py`, `knowledge.py`, `requirements.txt`).
   The course repo auto-clones at startup if `course-repo/` isn't present.
3. Add `HF_TOKEN` as a **Space secret** (Settings → Variables and secrets).
4. ⚠️ The CodeAgent executes model-written Python in smolagents' restricted local executor.
   For a personal tool that's fine; if you make the Space public, add authentication or keep
   it private — and note progress/notes are stored in the Space's ephemeral disk.

## Notes & limitations

- Conversation memory is kept per browser session (reset with **🗑️ New chat**); very long
  sessions auto-trim after ~60 agent steps to stay within context limits.
- Quiz scores and progress are recorded by the agent when you tell it — say "record that".
- Preview mode can't run quizzes or save progress; it only retrieves course excerpts.
