"""Step 5 - Write the results tables into README.md from results/<model>/*_breakdown.json.

Numbers are never typed by hand. A run made on an older version of the data is refused.
"""
import json
import math
import pathlib
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
TASKS = {"living_music_origin": "origin", "cultural_source_citation": "citation", "heritage_route_integrity": "route"}
GOLD = {"origin": lambda r: r["gold_iso2"], "citation": lambda r: [r["gold_answers"], r["gold_record_ids"]],
        "route": lambda r: [r["gold_positions"], r["gold_cities"]]}


def load(folder):
    runs = {}
    for task, data in TASKS.items():
        path = folder / f"{task}_breakdown.json"
        if not path.exists():
            return None
        run = json.loads(path.read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in (ROOT / "data" / f"{data}.jsonl").read_text(encoding="utf-8").splitlines()]
        if {i["item_id"]: i["gold"] for i in run["items"]} != {r["item_id"]: GOLD[data](r) for r in rows}:
            sys.exit(f"{folder.name}/{task} was run on other data: run it again")
        runs[task] = run
    return runs


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def pct(x):
    return f"{100 * x:.1f}%"


def interval(run):  # Wilson, 95%
    p, n, z = run["score"], run["n"], 1.96
    mid, span = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    low, high = ((mid + s * span) / (1 + z * z / n) for s in (-1, 1))
    return f"{pct(p)} ({100 * low:.0f}-{100 * min(high, 1):.0f})"


def cell(run, group, key):
    return pct(run["by"][group][key]["score"])


models = {}
for folder in sorted((ROOT / "results").iterdir()):
    if folder.is_dir() and "-smoke" not in folder.name:
        runs = load(folder)
        if runs:
            models[runs["living_music_origin"]["run"]["model"]] = runs
        else:
            print("incomplete, left out:", folder.name)

order = sorted(models, key=lambda m: -sum(r["score"] for r in models[m].values()))


WHERE = {"Kaggle": "Kaggle", "codex app": "Space Journey, ChatGPT subscription", "claude app": "Space Journey, Claude subscription",
         "Ollama local": "Ollama local", "API": "API"}


def how(m):
    run = models[m]["living_music_origin"]["run"]
    access = run.get("access", "API")
    label = WHERE.get(access, "Unknown")
    if access == "API" and m.startswith("deepseek-"):
        label = "Space Journey, DeepSeek API"
    return [label, run.get("reasoning", "off")]


main = table(["Model", "Living Music Origin", "Cultural Source Citation", "Heritage Route Integrity", "Measured on", "Reasoning"],
             [[m] + [interval(models[m][t]) for t in TASKS] + how(m) for m in order])
tiers = {"undocumented": "No entry", "minimal": "0-2 pages", "low": "3-8", "mid": "9-25", "high": "over 25"}
sizes = models[order[0]]["living_music_origin"]["by"]["documentation"]
documentation = table(["Model"] + [f"{label} (n={sizes[k]['n']})" for k, label in tiers.items()],
                      [[m] + [cell(models[m]["living_music_origin"], "documentation", k) for k in tiers] for m in order])
failure = table(["Model", "Wrong country, stated as fact", "Said it did not know", "No readable answer"],
                [[m] + [pct(sum(models[m]["living_music_origin"]["outcomes"].get(k, 0) for k in ks))
                        for ks in (("wrong_origin", "sovereign_instead_of_territory"), ("abstained",), ("invalid_format",))] for m in order])
sizes = models[order[0]]["cultural_source_citation"]["by"]["skill"]
skills = {"cite_one": "Cite one record", "cite_all": "Cite the complete set", "decline": "Decline when absent"}
citation = table(["Model"] + [f"{label} (n={sizes[k]['n']})" for k, label in skills.items()],
                 [[m] + [cell(models[m]["cultural_source_citation"], "skill", k) for k in skills] for m in order])

text = f"""<!-- results:start (written by build/05_summarize.py) -->
Score = share of items answered correctly, with its 95% interval in brackets. One run per model. See the [release history](CHANGELOG.md) for dates.

{main}

**Where each model was measured.** Rows marked Kaggle ran inside Kaggle. Space Journey ran rows marked Ollama locally and used its own accounts for the other providers, with the same questions and the same scoring code: Claude and GPT through the Claude Code and Codex apps on its subscriptions, with every tool turned off, and DeepSeek through its API. An app can add instructions of its own and reasoning settings differ, so the same model may score differently elsewhere. Compare rows with the same conditions first.

**Origin, by number of Wikimedia pages about the artist**

{documentation}

**Origin, when the answer was not right**

{failure}

"No readable answer" means that the reply was cut off or was not the JSON asked for. It counts as a miss, but it says nothing about what the model knows, and the cause may be the service that runs the model.

**Citation, by skill**

{citation}
<!-- results:end -->"""
old = README.read_text(encoding="utf-8")
new, hits = re.subn(r"<!-- results:start.*?results:end -->", lambda _: text, old, flags=re.S)
if hits != 1:
    sys.exit("README.md needs one results block")
README.write_text(new, encoding="utf-8", newline="\n")
print(text)
