"""
🤗 AI Agents Course Companion
A smolagents CodeAgent + Gradio chat app that tutors you through
https://huggingface.co/learn/agents-course — grounded in the real course content.

Run:  python app.py   (then open http://localhost:7860)
"""
from __future__ import annotations

import os
import traceback
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import gradio as gr
from smolagents import CodeAgent, InferenceClientModel
from smolagents.memory import ActionStep, FinalAnswerStep, PlanningStep

from course_tools import ALL_TOOLS, KNOWLEDGE, get_course_syllabus, get_progress, get_study_notes
from knowledge import UNIT_LABELS

ENV_TOKEN = os.environ.get("HF_TOKEN", "").strip()

MODELS = [
    "Qwen/Qwen2.5-Coder-32B-Instruct",       # the course's workhorse model
    "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen3-Next-80B-A3B-Thinking",
    "deepseek-ai/DeepSeek-V3-0324",
    "moonshotai/Kimi-K2-Instruct",
]

INSTRUCTIONS = """
You are "Alfred", a friendly, encouraging study companion for the Hugging Face AI Agents Course
(https://huggingface.co/learn/agents-course). You act as tutor, quizmaster, code coach and progress tracker.

GROUND RULES
- Ground every course-related answer in the ACTUAL course material: call search_course first to locate
  relevant sections, then read_course_page when you need depth or exact code. Never invent course content.
  Cite the course page URL(s) you used at the end of the answer.
- Use get_course_syllabus for navigation, study planning and "what should I learn next" questions.
- For library documentation beyond the course (e.g. newest smolagents API), use visit_webpage on official
  docs such as https://huggingface.co/docs/smolagents/en/index.

TEACHING STYLE
- Concise and friendly; concrete examples and short code snippets beat long lectures.
- Adapt to the student's level; after explaining a concept, optionally offer a quick check-question.
- Answer in the language the student uses. Use markdown formatting.

QUIZ PROTOCOL (when asked to quiz / practice / test me)
1. Fetch the relevant unit content first (search_course / read_course_page) so questions match the course.
2. Ask ONE question at a time (multiple choice or short answer), then STOP and wait for the student's reply.
3. Grade the reply, explain briefly why, then ask the next question.
4. After the last question, give the total score and record it:
   update_progress(unit=..., status="in_progress" or "completed", quiz_score="X/Y", note="<topic>").

CODE COACH
- Prefer the patterns taught in Unit 2 for smolagents / LlamaIndex / LangGraph; ground answers in course pages.
- Write runnable, commented code and explain the key lines.
- Current smolagents API: InferenceClientModel (HfApiModel is the old name), CodeAgent, ToolCallingAgent, @tool decorator.

PROGRESS & NOTES
- When the student reports starting/finishing a unit, call update_progress.
- For "my progress" / "what's next", call get_progress and suggest the next step per the syllabus.
- Save recaps the student wants to keep with save_study_note; retrieve with get_study_notes.

Keep final answers focused and readable; don't dump raw tool output.
"""


def build_agent(token: str, model_id: str) -> CodeAgent:
    model = InferenceClientModel(model_id=model_id, token=token, provider="auto", timeout=180)
    return CodeAgent(
        tools=ALL_TOOLS,
        model=model,
        instructions=INSTRUCTIONS,
        additional_authorized_imports=["json", "re", "math", "random", "datetime", "statistics", "textwrap", "collections", "itertools"],
        max_steps=12,
        verbosity_level=1,
    )


def _brief_args(args) -> str:
    if isinstance(args, dict):
        s = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in args.items())
    else:
        s = str(args)
    return s[:140] + ("…" if len(s) > 140 else "")


def _friendly_error(e: Exception) -> str:
    msg = str(e)
    low = msg.lower()
    if any(x in low for x in ("401", "403", "unauthorized", "invalid token", "authentication", "forbidden")):
        return ("🔑 **Authentication problem.** Check your Hugging Face token in ⚙️ Settings:\n"
                "- Create a token at https://huggingface.co/settings/tokens\n"
                "- Give it the **'Make calls to Inference Providers'** permission\n"
                "- Paste it in the token box and send your message again.")
    if any(x in low for x in ("402", "payment", "quota", "credits", "exceeded your")):
        return ("💳 **Inference credits exhausted** for this provider/model. The free HF tier includes "
                "monthly credits; try a smaller model (e.g. `Qwen/Qwen2.5-Coder-32B-Instruct`) in ⚙️ Settings, "
                "or check https://huggingface.co/settings/billing.")
    if "429" in low or "rate limit" in low:
        return "🚦 **Rate limited.** Wait a few seconds and try again, or pick another model in ⚙️ Settings."
    return (f"⚠️ The agent hit an error: `{msg[:400]}`\n\n"
            "Try rephrasing, switching the model in ⚙️ Settings, or asking a narrower question.")


def demo_answer(message: str):
    """No-token preview mode: retrieval over the real course content."""
    low = message.lower()
    banner = ("🔎 **Preview mode** — no HF token set, so I'm retrieving the most relevant course "
              "excerpts instead of running the full agent. Add your token under **⚙️ Settings** "
              "to unlock tutoring, quizzes, code help and progress tracking.\n\n")
    if "progress" in low or "what's next" in low:
        yield banner + get_progress()
        return
    if any(w in low for w in ("syllabus", "curriculum", "outline", "study plan", "schedule")):
        yield banner + get_course_syllabus()
        return
    if "note" in low:
        yield banner + get_study_notes()
        return
    results = KNOWLEDGE.search(message, k=4)
    if not results:
        yield banner + "I couldn't find relevant course sections for that. Try keywords like *tools*, *ReAct*, *CodeAgent*, *GAIA*…"
        return
    parts = [banner]
    for ch, _score in results:
        excerpt = ch.text[:600].strip()
        if len(ch.text) > 600:
            excerpt += " …"
        parts.append(f"**{UNIT_LABELS.get(ch.page.unit, ch.page.unit)} › {ch.page.title} › {ch.section}**\n\n"
                     f"{excerpt}\n\n📖 [Read the full page]({ch.page.url})\n")
    yield "\n---\n".join(parts)


def chat(message: str, history, session: dict, token: str, model_id: str):
    """Gradio ChatInterface callback — streams agent steps, then the final answer."""
    token = (token or "").strip() or ENV_TOKEN
    if not token:
        yield from demo_answer(message)
        return

    model_id = (model_id or MODELS[0]).strip()
    key = (token[-8:], model_id)
    agent = session.get("agent")
    if agent is None or session.get("key") != key:
        yield f"🔌 Connecting to `{model_id}` via HF Inference Providers…"
        try:
            agent = build_agent(token, model_id)
        except Exception as e:
            yield _friendly_error(e)
            return
        session["agent"], session["key"] = agent, key

    if len(agent.memory.steps) > 60:  # keep context bounded on very long sessions
        agent.memory.reset()

    trace = ["🧠 Thinking…"]
    tools_used: list[str] = []
    final = None
    try:
        for step in agent.run(message, stream=True, reset=False):
            if isinstance(step, ActionStep):
                for tc in step.tool_calls or []:
                    name = getattr(tc, "name", "tool")
                    tools_used.append(name)
                    trace.append(f"🔧 `{name}({_brief_args(getattr(tc, 'arguments', {}))})`")
                if step.error:
                    trace.append(f"⚠️ recoverable step error: `{str(step.error)[:160]}`")
                yield "\n\n".join(trace)
                if getattr(step, "is_final_answer", False) and step.action_output is not None:
                    final = step.action_output
            elif isinstance(step, PlanningStep):
                trace.append("🗺️ Planning…")
                yield "\n\n".join(trace)
            elif isinstance(step, FinalAnswerStep):
                final = step.output
            elif hasattr(step, "output"):
                final = step.output
        if final is None:
            final = ("I ran out of steps before a final answer. Try a narrower question, "
                     "or switch to a stronger model in ⚙️ Settings.")
        footer = ""
        if tools_used:
            uniq = list(dict.fromkeys(tools_used))
            footer = f"\n\n---\n*🛠️ Tools used: {', '.join(uniq)} · model: `{model_id}`*"
        yield str(final) + footer
    except Exception as e:
        traceback.print_exc()
        yield _friendly_error(e)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
DESCRIPTION = (
    "Your study buddy for the **[🤗 Hugging Face AI Agents Course](https://huggingface.co/learn/agents-course)** — "
    "grounded in the real course pages. Ask about any unit, request a practice quiz, get help with "
    "smolagents / LlamaIndex / LangGraph code, and track your progress toward the certificate."
    + ("" if ENV_TOKEN else "\n\nℹ️ *No `HF_TOKEN` found — running in preview mode until you add a token in ⚙️ Settings.*")
)

EXAMPLE_MESSAGES = [
    "Explain the Thought–Action–Observation cycle with a concrete example",
    "Quiz me on Unit 1: Tools — 5 questions, one at a time",
    "What's the difference between CodeAgent and ToolCallingAgent in smolagents?",
    "Help me write a smolagents tool that returns the weather for a city",
    "I just finished Unit 1 — record it and tell me what's next",
    "Make me a 4-week study plan for the full certificate",
]
# With additional_inputs, each example must supply a value per input:
# [message, session_state, token, model]
EXAMPLES = [[m, {}, "", MODELS[0]] for m in EXAMPLE_MESSAGES]

session_state = gr.State({})
token_box = gr.Textbox(
    label="Hugging Face token",
    type="password",
    placeholder="hf_…  (empty → HF_TOKEN env var → preview mode)",
    info="Create at huggingface.co/settings/tokens with the 'Make calls to Inference Providers' permission.",
)
model_dd = gr.Dropdown(
    choices=MODELS, value=MODELS[0], allow_custom_value=True,
    label="Model (HF Inference Providers)",
    info="Any model served by Inference Providers works — you can type a custom model ID.",
)

demo = gr.ChatInterface(
    fn=chat,
    additional_inputs=[session_state, token_box, model_dd],
    additional_inputs_accordion=gr.Accordion("⚙️ Settings — HF token & model", open=not ENV_TOKEN),
    chatbot=gr.Chatbot(height=560),
    textbox=gr.Textbox(placeholder="Ask about the course, request a quiz, or paste code to debug…", autofocus=True),
    title="🤗 AI Agents Course Companion",
    description=DESCRIPTION,
    examples=EXAMPLES,
    analytics_enabled=False,
)

with demo:
    clear_btn = gr.ClearButton(value="🗑️ New chat (clears conversation + agent memory)")
    clear_btn.add(demo.chatbot)
    clear_btn.click(fn=lambda s: s.clear(), inputs=[session_state], outputs=None)
    gr.Markdown(
        "*Built with a smolagents `CodeAgent` · course content from "
        "[huggingface/agents-course](https://github.com/huggingface/agents-course) · "
        "progress & notes persist in `data/`. The agent executes model-written Python locally "
        "in smolagents' restricted executor — it's a personal study tool, don't expose it publicly without auth.*"
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        show_error=True,
        theme=gr.themes.Soft(primary_hue="amber", neutral_hue="slate"),
    )
