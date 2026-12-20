import json
import os
import re
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Optional

import gradio as gr
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_openai import ChatOpenAI

from agent import build_paper2kernel_graph
from papers import fetch_paper
from spec import AlgorithmSpecification

RUNS_DIR = Path(__file__).parent / "runs"

# Hosted deployments must not persist user work on the server. Set P2K_EPHEMERAL=1
# to keep everything in the browser instead. ponytail: single switch, no config file.
EPHEMERAL = os.environ.get("P2K_EPHEMERAL") == "1"


def _load_env() -> None:
    """Prefill settings from .env so the key survives restarts."""
    env_file = Path(__file__).parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _make_llm(base_url: str, api_key: str, model_id: str) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=base_url.strip(),
        api_key=api_key.strip(),
        model=model_id.strip(),
        temperature=0,
        timeout=180,
        max_retries=1,
    )


def _summarize(node: str, update: dict) -> str:
    if node == "ingest_and_extract":
        spec = update.get("algorithm_spec")
        if not spec:
            return "Ingested input, but no specification was extracted."
        return (
            f"**Specification extracted: {spec.name}**\n\n"
            f"- Invariants: {len(spec.invariants)}\n"
            f"- Edge cases: {len(spec.edge_cases)}\n"
            f"- Complexity: {spec.complexity_notes}"
        )
    if node == "synthesize_properties":
        return f"**{len(update.get('property_tests', []))} property tests synthesized**"
    if node == "implement_or_repair":
        return (
            f"**Attempt {update.get('attempt')}** - {update.get('change_summary', '')}"
        )
    if node == "verify_and_check_regressions":
        passed = len(update.get("passing_checks", []))
        failed = len(update.get("failing_checks", []))
        line = f"**Verified: {passed} passing, {failed} failing**"
        if update.get("regression_context"):
            line += f"\n\nRegression detected on `{update['regression_context']['broken_check']}`"
        return line
    if node == "mutation_check":
        from mutate import format_report
        return format_report(update.get("mutation") or {},
                             update.get("mutation_history"))
    if node == "strengthen_tests":
        return (f"**Strengthening round {update.get('strengthen_rounds')}**: "
                f"{update.get('strengthen_kept')} new test(s) kept "
                "(proposals failing the original implementation are discarded)")
    if node == "finalize":
        return f"**{update.get('status')}** - {update.get('stop_reason')}"
    return f"`{node}`"


def _save_run(final_state: dict, code: str, history: list, elapsed: float,
              usage: Optional[dict] = None, model: str = "") -> Optional[Path]:
    """Save code, inferred spec and generated tests so a run is auditable."""
    spec = final_state.get("algorithm_spec")
    tests = final_state.get("property_tests") or []
    report = {
        "model": model,
        "spec": spec.model_dump() if spec else None,
        "property_tests": tests,
        "status": final_state.get("status"),
        "stop_reason": final_state.get("stop_reason"),
        "attempts": final_state.get("attempt"),
        "passing": [c["name"] for c in final_state.get("passing_checks", [])],
        "failing": final_state.get("failing_checks", []),
        "mutation": final_state.get("mutation"),
        "mutation_history": final_state.get("mutation_history"),
        "strengthen_rounds": final_state.get("strengthen_rounds"),
        "elapsed_s": round(elapsed, 1),
        "usage": usage or {},
        "transcript": history,
    }
    if EPHEMERAL:
        return None

    RUNS_DIR.mkdir(exist_ok=True)
    name = spec.name if spec else "solution"
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "solution"
    run_dir = RUNS_DIR / f"{slug}_{int(time.time())}"
    run_dir.mkdir()

    (run_dir / "solution.py").write_text(code, encoding="utf-8")
    (run_dir / "test_solution.py").write_text(
        code + "\n\n" + "\n\n".join(tests), encoding="utf-8"
    )
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return run_dir


def _run_record(run_dir: Path) -> dict:
    """One row for the history table, read back from disk."""
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    spec = report.get("spec") or {}
    return {
        "run": run_dir.name,
        "algorithm": spec.get("name", "?"),
        "status": report.get("status"),
        "attempts": report.get("attempts"),
        "tests": len(report.get("property_tests") or []),
        "failing": len(report.get("failing") or []),
        "seconds": report.get("elapsed_s"),
    }


def list_runs() -> list[dict]:
    if not RUNS_DIR.exists():
        return []
    rows = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if d.is_dir() and (d / "report.json").exists():
            try:
                rows.append(_run_record(d))
            except (OSError, ValueError):
                continue
    return rows


def load_run(run_name: str):
    """Restore a past run's transcript and code into the UI."""
    if not run_name:
        return gr.update(), gr.update()
    run_dir = RUNS_DIR / run_name
    if not (run_dir / "report.json").exists():
        return gr.update(), gr.update()
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    code_path = run_dir / "solution.py"
    code = code_path.read_text(encoding="utf-8") if code_path.exists() else ""
    return report.get("transcript") or [], code


def export_bundle(code: str, history: list, sessions: list):
    """Zip the current run so a user can keep or inspect everything."""
    if not code and not history:
        return gr.update()
    out_dir = Path(tempfile.gettempdir()) / "paper2kernel_exports"
    out_dir.mkdir(exist_ok=True)
    zip_path = out_dir / f"paper2kernel_{int(time.time())}.zip"

    report = {"transcript": history or [], "sessions_in_browser": len(sessions or [])}
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("solution.py", code or "")
        zf.writestr("chat.json", json.dumps(report, indent=2, ensure_ascii=False))
        for s in sessions or []:
            zf.writestr(
                f"runs/{re.sub(r'[^a-zA-Z0-9_-]+', '_', s.get('title', 'run'))[:60]}.py",
                s.get("code") or "",
            )
    # Gradio FileData validates path as str; a Path object errors.
    return str(zip_path)


def _usage(cb) -> dict:
    """Sum token usage across every model the run touched."""
    total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "calls": 0}
    for model_usage in (cb.usage_metadata or {}).values():
        total["input_tokens"] += model_usage.get("input_tokens", 0)
        total["output_tokens"] += model_usage.get("output_tokens", 0)
        total["total_tokens"] += model_usage.get("total_tokens", 0)
        total["calls"] += 1
    return total


def _usage_line(u: dict) -> str:
    return (
        f"**{u['calls']} model(s)** · "
        f"{u['input_tokens']:,} in / {u['output_tokens']:,} out / "
        f"{u['total_tokens']:,} total tokens"
    )


def run_agent(message: str, history: list, base_url: str, api_key: str,
              model_id: str, max_attempts: int, method: str,
              strengthen: bool = False, strengthen_rounds: int = 1,
              history_out: Optional[list] = None,
              code_out: Optional[str] = None,
              spec_out: Optional[dict] = None,
              tests_out: Optional[str] = None):
    """One run. If history_out/code_out are given, resume from that state."""
    resuming = bool(history_out) and bool(code_out)
    history = list(history_out) if resuming else (history or [])
    if not resuming:
        if not message.strip():
            yield history, gr.update(), "", gr.update(), gr.update(), gr.update()
            return
        api_key = api_key.strip() or os.environ.get("API_KEY", "")
        if not api_key or not base_url.strip() or not model_id.strip():
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant",
                 "content": "Set base URL, API key and model id in the settings panel first."},
            ]
            yield history, gr.update(), "", gr.update(), gr.update(), gr.update()
            return
        history = history + [{"role": "user", "content": message}]
    history = history + [{"role": "assistant", "content": "_starting..._"}]
    yield history, gr.update(), "", gr.update(), gr.update(), gr.update()

    log: list[str] = []
    final_state: dict = {}
    code = code_out or ""
    spec = None
    mutation = None
    tests: list[str] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "calls": 0}
    try:
        if resuming:
            source = ""
        else:
            # An arXiv id or URL is fetched; anything else is passed through as text.
            log.append("_resolving input..._")
            history[-1] = {"role": "assistant", "content": "\n\n".join(log)}
            yield history, code, "", None, "", None
            fetched = fetch_paper(message)
            source = fetched["source"]
            if fetched["meta"]:
                log = [f"**Fetched: {fetched['title']}** "
                       f"(`{fetched['meta']['id']}`, {len(source):,} chars)"]
                if fetched["meta"].get("pdf_error"):
                    log.append(f"_Full text unavailable, used abstract only: "
                               f"{fetched['meta']['pdf_error'][:120]}_")
            else:
                log = []

        graph = build_paper2kernel_graph(
            _make_llm(base_url, api_key, model_id), method or "function_calling"
        )
        if resuming:
            # Split on top-level test definitions, never on blank lines: a blank
            # line inside a body would shred the suite into invalid fragments.
            fragments = re.split(r"(?m)^(?=def test_prop_\d+\s*\()",
                                 (tests_out or "").strip())
            seeds = {
                "algorithm_spec": AlgorithmSpecification(**(spec_out or {})),
                "candidate_code": code_out,
                "property_tests": [f.strip() for f in fragments if f.strip()],
                "attempt": 0,
                "max_attempts": int(max_attempts),
                "passing_checks": [],
                "failing_checks": [],
                "historically_passed": [],
                "regression_context": None,
                "strengthen": bool(strengthen),
                "strengthen_max_rounds": int(strengthen_rounds),
            }
            log.append("**Resuming** with a fresh attempt budget")
        else:
            seeds = {"paper_source": source, "max_attempts": int(max_attempts),
                     "strengthen": bool(strengthen),
                     "strengthen_max_rounds": int(strengthen_rounds)}
        usage_cb = UsageMetadataCallbackHandler()
        started = time.time()
        for chunk in graph.stream(
            seeds,
            config={
                "recursion_limit": int(max_attempts) * 2 + int(strengthen_rounds) * 4 + 10,
                "callbacks": [usage_cb],
            },
            stream_mode="updates",
        ):
            for name, node_update in chunk.items():
                if not isinstance(node_update, dict):
                    continue
                log.append(_summarize(name, node_update))
                final_state.update(node_update)
                if node_update.get("candidate_code"):
                    code = node_update["candidate_code"]
                if node_update.get("algorithm_spec") is not None:
                    spec = node_update["algorithm_spec"]
                if node_update.get("property_tests"):
                    tests = node_update["property_tests"]
                if node_update.get("mutation") is not None:
                    mutation = node_update["mutation"]
                # Live cost, so a runaway run is visible before it finishes.
                usage = _usage(usage_cb)
                history[-1] = {
                    "role": "assistant",
                    "content": "\n\n".join(log)
                    + f"\n\n_{_usage_line(usage)}_\n\n_running..._",
                }
                yield history, code, "", spec.model_dump() if spec else None, "\n\n".join(tests), mutation
        elapsed = time.time() - started

        code = final_state.get("candidate_code") or code
        if code:
            out_path = _save_run(final_state, code, history, elapsed, usage)
            log.append(f"Saved to `{out_path}`" if out_path else "Saved in your browser only")
        log.append(f"Finished in {elapsed:.1f}s")
        log.append(_usage_line(usage))

        history[-1] = {"role": "assistant", "content": "\n\n".join(log)}
    except Exception as exc:
        log.append(f"**Run failed:** `{type(exc).__name__}: {exc}`")
        history[-1] = {"role": "assistant", "content": "\n\n".join(log)}
        code = code or ""

    yield (
        history, code, "",
        spec.model_dump() if spec else None,
        "\n\n".join(tests),
        mutation,
    )


def save_session(history: list, code: str, sessions: list, model_id: str):
    """Append the finished conversation to browser-local session history.

    Lives in localStorage only; the API key is never passed in here.
    """
    history = history or []
    if not history:
        return sessions or [], gr.update()

    # Browser-stored sessions may predate the current format; keep only
    # well-formed entries so one stale record cannot error the picker.
    sessions = [s for s in (sessions or [])
                if isinstance(s, dict) and "id" in s and "title" in s]
    first_user = next(
        (m["content"] for m in history
         if isinstance(m, dict) and m.get("role") == "user"
         and isinstance(m.get("content"), str)), "untitled"
    )
    sessions.insert(0, {
        "id": int(time.time() * 1000),
        "title": first_user.strip().splitlines()[0][:70],
        "history": history,
        "code": code or "",
        "model": model_id,
    })
    sessions = sessions[:25]
    return sessions, gr.update(
        choices=[(s["title"], s["id"]) for s in sessions],
        value=sessions[0]["id"],
    )


def load_session(session_id, sessions: list):
    for s in sessions or []:
        if isinstance(s, dict) and str(s.get("id")) == str(session_id):
            return s.get("history") or [], s.get("code") or ""
    return gr.update(), gr.update()


_load_env()

with gr.Blocks(title="Paper2Kernel") as demo:
    gr.Markdown(
        "# Paper2Kernel\n"
        "Paste an arXiv paper, a paper excerpt, or a plain idea. "
        "The agent extracts a spec, writes property tests, then implements and repairs "
        "until the tests pass."
    )
    sessions_state = gr.BrowserState([], storage_key="p2k_sessions")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Model")
            base_url = gr.Textbox(
                label="Base URL",
                placeholder="https://api.openai.com/v1",
                value=os.environ.get("BASE_URL", "https://api.openai.com/v1"),
            )
            api_key = gr.Textbox(
                label="API key", type="password",
                # Never prefill the secret into the page; an API_KEY in
                # .env is picked up server-side when this box is empty.
                value="",
                placeholder="Leave empty to use API_KEY from .env",
                info="Not saved. Lives in this tab only.",
            )
            model_id = gr.Textbox(
                label="Model id",
                placeholder="gpt-4o-mini",
                value=os.environ.get("MODEL_ID", "gpt-4o-mini"),
            )
            max_attempts = gr.Slider(
                label="Max attempts", minimum=1, maximum=15, step=1, value=5
            )
            method = gr.Dropdown(
                label="Structured output mode",
                choices=["function_calling", "json_schema", "json_mode"],
                value="function_calling",
            )
            strengthen = gr.Checkbox(
                label="Mutation check + strengthen tests (slower, opt-in)",
                value=False,
            )
            strengthen_rounds = gr.Slider(
                label="Strengthening rounds", minimum=1, maximum=3, step=1,
                value=1,
            )
            gr.Markdown(
                "<sub>Any OpenAI-compatible endpoint works: OpenRouter, Groq, "
                "vLLM, llama.cpp server, LM Studio, Ollama `/v1`. "
                "The base URL usually needs the `/v1` suffix. "
                "If the model rejects tool calls, switch structured output mode.</sub>"
            )
            gr.Markdown("### Sessions")
            session_picker = gr.Dropdown(
                label="Past runs (this browser)",
                choices=[],
                interactive=True,
            )
            load_btn = gr.Button("Load selected")
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Agent", height=480, show_label=False)
            with gr.Row():
                textbox = gr.Textbox(
                    placeholder="arXiv id (1706.03762), an arXiv URL, a paper "
                                "excerpt, or just an idea...",
                    show_label=False,
                    scale=9,
                    lines=3,
                )
                submit = gr.Button("Run", variant="primary", scale=1)
            code_out = gr.Code(label="Implementation", language="python", lines=20)
            with gr.Accordion("Specification and generated tests", open=False):
                spec_out = gr.JSON(label="Inferred specification")
                tests_out = gr.Code(label="Generated property tests", language="python")
            with gr.Accordion("Mutation report", open=False):
                mutation_out = gr.JSON(label="Mutation score and surviving mutants")
            with gr.Row():
                keep_going = gr.Button("Keep going (another round)")
                export_btn = gr.Button("Download .zip")
                file_out = gr.File(label="Export", interactive=False)

    for trigger in (textbox.submit, submit.click):
        trigger(
            run_agent,
            inputs=[textbox, chatbot, base_url, api_key, model_id, max_attempts, method,
                    strengthen, strengthen_rounds],
            outputs=[chatbot, code_out, textbox, spec_out, tests_out, mutation_out],
        ).then(
            save_session,
            inputs=[chatbot, code_out, sessions_state, model_id],
            outputs=[sessions_state, session_picker],
        )

    keep_going.click(
        run_agent,
        inputs=[textbox, chatbot, base_url, api_key, model_id, max_attempts, method,
                strengthen, strengthen_rounds,
                chatbot, code_out, spec_out, tests_out],
        outputs=[chatbot, code_out, textbox, spec_out, tests_out, mutation_out],
    )

    export_btn.click(
        export_bundle,
        inputs=[code_out, chatbot, sessions_state],
        outputs=[file_out],
    )

    load_btn.click(
        load_session,
        inputs=[session_picker, sessions_state],
        outputs=[chatbot, code_out],
    )

    demo.load(
        lambda s: gr.update(choices=[
            (x["title"], x["id"]) for x in (s or [])
            if isinstance(x, dict) and "title" in x and "id" in x
        ]),
        inputs=[sessions_state],
        outputs=[session_picker],
    )

if __name__ == "__main__":
    demo.launch()
