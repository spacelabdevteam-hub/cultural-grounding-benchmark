"""Run the Kaggle task files unchanged against any OpenAI-compatible endpoint.

Local and free:  python run_local.py --model qwen3:14b
DeepSeek:        python run_local.py --model deepseek-flash --base-url https://api.deepseek.com --key-env DEEPSEEK_API_KEY
Subscriptions:   python run_local.py --model gpt-6-luna --cli codex      (or --cli claude), signed in beforehand

Results go to results/<model>/ (score, 95% interval, breakdown and every answer).
"""
import argparse
import hashlib
import json
import os
import pathlib
import runpy
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent
TASKS = ["living_music_origin", "cultural_source_citation", "heritage_route_integrity"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--base-url", default="http://localhost:11434/v1")
ap.add_argument("--key-env", help="name of the variable holding the API key (environment or the project .env)")
ap.add_argument("--cli", choices=["claude", "codex"], help="ask through a signed-in command-line app instead of an API")
ap.add_argument("--task", choices=TASKS, action="append")
ap.add_argument("--limit", type=int, default=0, help="evenly spaced subset, for smoke tests only")
ap.add_argument("--jobs", type=int, default=4)
args = ap.parse_args()


def read_key(name):
    if not name:
        return "local"
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT.parents[1] / ".env"
    for line in env.read_text(encoding="utf-8").splitlines() if env.exists() else []:
        if line.split("=", 1)[0].strip() == name:
            return line.split("=", 1)[1].strip().strip("\"'")
    sys.exit(f"{name} not found")


out = ROOT / "results" / (args.model.replace(":", "-").replace("/", "-") + (f"-smoke{args.limit}" if args.limit else ""))
out.mkdir(parents=True, exist_ok=True)
os.environ.update(CGB_DATA=str(ROOT / "data"), CGB_LIMIT=str(args.limit), CGB_JOBS=str(args.jobs))
os.chdir(out)  # the SDK writes its run files to the working directory

import openai  # noqa: E402

import kaggle_benchmarks as kbench  # noqa: E402
from kaggle_benchmarks.actors.llms import LLMResponse, OpenAI  # noqa: E402

NUM_CTX = 12288
usage = {"input_tokens": 0, "output_tokens": 0}


def ollama_chat(messages):
    """Native API: the OpenAI-style route cannot set the context size and silently cuts long prompts."""
    body = {"model": args.model, "messages": messages, "stream": False, "think": False,
            "options": {"num_ctx": NUM_CTX, "num_predict": 1200, "temperature": 0, "seed": 0}}
    req = urllib.request.Request(args.base_url.replace("/v1", "/api/chat"), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    if r["prompt_eval_count"] + 1200 > NUM_CTX:
        raise RuntimeError(f"prompt of {r['prompt_eval_count']} tokens does not fit in {NUM_CTX}")
    return LLMResponse(content=r["message"]["content"],
                       meta={"input_tokens": r["prompt_eval_count"], "output_tokens": r["eval_count"]})


# --- command-line apps: every tool is off and the working folder is empty, so the model can only answer from memory
EMPTY = tempfile.mkdtemp(prefix="cgb-empty-")
EFFORT = "medium"
PLAIN = "Answer the user's question directly."
CODEX_OFF = ("apps auth_elicitation browser_use browser_use_external computer_use goals hooks image_generation in_app_browser memories mentions_v2 "
             "multi_agent plugins remote_plugin shell_snapshot shell_tool skill_mcp_dependency_install skill_search sleep_tool tool_suggest "
             "unified_exec view_image workspace_dependencies code_mode_host").split()
CODEX_SET = ["web_search='disabled'", "skills.include_instructions=false", "skills.bundled.enabled=false", "project_doc_max_bytes=0",
             "include_permissions_instructions=false", "include_apps_instructions=false", "include_collaboration_mode_instructions=false",
             "include_environment_context=false", f"model_reasoning_effort='{EFFORT}'"]


def program(name):
    if name == "claude":
        found = [pathlib.Path(os.environ.get("APPDATA", "")) / "npm/node_modules/@anthropic-ai/claude-code/bin/claude.exe"]
    else:
        found = sorted((pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "OpenAI/Codex/bin").glob("*/codex.exe"))
    return next((str(f) for f in reversed(found) if f.exists()), None) or shutil.which(name) or sys.exit(f"{name} is not installed")


def cli_chat(prompt):
    if args.cli == "claude":
        cmd = [program("claude"), "-p", "--model", args.model, "--effort", EFFORT, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
               "--disable-slash-commands", "--no-session-persistence", "--system-prompt", PLAIN, "--output-format", "json"]
    else:
        plain = pathlib.Path(EMPTY).with_suffix(".md")
        plain.write_text(PLAIN, encoding="utf-8")
        cmd = [program("codex"), "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
               "-s", "read-only", "-C", EMPTY, "-m", args.model, *[x for f in CODEX_OFF for x in ("--disable", f)],
               *[x for c in [*CODEX_SET, f"model_instructions_file='{plain}'"] for x in ("-c", c)], "-"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC", "OPENAI"))}  # the app's own sign-in only
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=EMPTY, env=env, timeout=240)
    events = [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")]
    if args.cli == "claude":
        end = events[-1] if events else {}
        if r.returncode or end.get("is_error") or end.get("num_turns") != 1:
            raise RuntimeError(f"claude: {end.get('result') or r.stderr[-300:]}")
        u = end["usage"]
        return end["result"], u["input_tokens"] + u["cache_read_input_tokens"] + u["cache_creation_input_tokens"], u["output_tokens"]
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    used = {i["type"] for i in items} - {"agent_message", "reasoning", "error"}
    says = [i["text"] for i in items if i["type"] == "agent_message"]
    end = next((e for e in events if e["type"] == "turn.completed"), None)
    if used or not says or not end:
        raise RuntimeError(f"codex: tools {used or 'none'}; {[e for e in events if 'error' in e['type'] or 'failed' in e['type']] or r.stderr[-300:]}")
    return says[-1], end["usage"]["input_tokens"], end["usage"]["output_tokens"]


REPLIES = pathlib.Path("replies.jsonl")  # an interrupted run resumes here instead of spending the subscription twice
lock = threading.Lock()
known = {r["key"]: r for r in map(json.loads, REPLIES.read_text(encoding="utf-8").splitlines())} if REPLIES.exists() else {}


def cli_reply(messages):
    prompt = "\n\n".join(str(m["content"]) for m in messages)
    key = hashlib.sha256(prompt.encode()).hexdigest()
    if key not in known:
        text, tokens_in, tokens_out = cli_chat(prompt)
        with lock, REPLIES.open("a", encoding="utf-8") as f:
            known[key] = {"key": key, "text": text, "input_tokens": tokens_in, "output_tokens": tokens_out}
            f.write(json.dumps(known[key], ensure_ascii=False) + "\n")
    r = known[key]
    return LLMResponse(content=r["text"], meta={k: r[k] for k in usage})


class Endpoint(OpenAI):
    """APIs answer without extended reasoning; command-line apps use EFFORT. The run records which."""

    def invoke(self, messages, system=None, **kw):
        kw = {k: v for k, v in kw.items() if v is not None}
        if args.cli:
            reply = cli_reply(list(self.serializer.dump_messages(messages)))
        elif "11434" in args.base_url:
            reply = ollama_chat(list(self.serializer.dump_messages(messages)))
        else:
            if "deepseek" in args.base_url:
                kw["extra_body"] = {"thinking": {"type": "disabled"}}
            reply = super().invoke(messages, system, **kw)
        for k in usage:
            usage[k] += reply.meta.get(k) or 0
        return reply


kbench.llm = Endpoint(openai.OpenAI(api_key=read_key(args.key_env), base_url=args.base_url, timeout=120), args.model,
                      support_temperature=True)
kbench.llm.stream_responses = False

for task in args.task or TASKS:
    start, before = time.time(), dict(usage)
    runpy.run_path(str(ROOT / "tasks" / f"{task}.py"))
    path = pathlib.Path(f"{task}_breakdown.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["run"] = {"model": args.model, "date": time.strftime("%Y-%m-%d"),
                   "access": f"{args.cli} app" if args.cli else ("Ollama local" if "11434" in args.base_url else "API"), "reasoning": EFFORT if args.cli else "off", "seconds": round(time.time() - start),
                   **{k: usage[k] - before[k] for k in usage}}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("   ", data["run"])
