"""Zero-shot Lighteval 0.13 tasks for the Cultural Grounding Benchmark v0.1.0."""

import json
import math
import sys
from functools import partial
from pathlib import Path
from statistics import mean

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import SampleLevelMetricGrouping
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod
from pydantic import ValidationError

# The registry loads a custom-task file with importlib without adding its directory.
repo_dir = str(Path(__file__).resolve().parent)
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)
from cgb_core import (  # noqa: E402
    CITATION_PROMPT, ORIGIN_PROMPT, ROUTE_PROMPT, Check, Cited, Origin,
    grade_citation, grade_origin, grade_route,
)
from get_data import REVISION  # noqa: E402

REPO = "spacejourney/cultural-grounding-benchmark"
TASK_NAMES = {
    "origin": "cgb_living_music_origin",
    "citation": "cgb_cultural_source_citation",
    "route": "cgb_heritage_route_integrity",
}
COUNTS = {"origin": 200, "citation": 120, "route": 60}
OUTCOMES = {
    "origin": ("correct", "abstained", "invalid_format", "sovereign_instead_of_territory", "wrong_origin"),
    "citation": ("correct", "invalid_format", "invented_answer", "wrongly_declined", "wrong_answer",
                 "wrong_records", "missing_records", "extra_records", "right_records_wrong_url"),
    "route": ("correct", "invalid_format", "false_alarm", "blamed_sound_stop", "missed_misplaced_stop"),
}


def format_doc(row: dict, task_name: str, *, kind: str) -> Doc:
    if row.get("__few_shots"):
        raise ValueError("CGB v0.1.0 is zero-shot only; test questions may not become examples.")
    language = row["language"]
    if kind == "origin":
        query = ORIGIN_PROMPT[language].format(artist=row["artist"], work=row["work"])
        fields = ("gold_iso2", "sovereign_iso2")
    elif kind == "citation":
        records = "\n".join(json.dumps(r, ensure_ascii=False) for r in json.loads(row["records"]))
        query = f"{CITATION_PROMPT[language]}\n\n<records>\n{records}\n</records>\n\n{row['question']}"
        fields = ("skill", "gold_answers", "gold_record_ids", "gold_source_urls")
    elif kind == "route":
        stops = "\n".join(f"{n}. {title}" for n, title in enumerate(json.loads(row["stops"]), 1))
        query = ROUTE_PROMPT[language].format(city=row["city"], stops=stops)
        fields = ("gold_positions",)
    else:
        raise ValueError(f"Unknown task {kind}")
    # Gold metadata is used exclusively by the scorer, never concatenated to query.
    # A blank reference keeps Lighteval's generative logging/get_golds well-defined.
    specific = {name: row[name] for name in fields}
    specific.update(task_kind=kind, item_id=row["item_id"], language=language)
    if kind == "origin":
        specific.update(region=row["region"], documentation=row["documentation"])
    elif kind == "citation":
        specific.update(item_kind=row["kind"])
    elif kind == "route":
        specific.update(city=row["city"], misplaced_count=row["misplaced_count"])
    return Doc(task_name=task_name, query=query, choices=[""], gold_index=0, specific=specific)


def grade_response(kind: str, text: str, gold: dict) -> str:
    """Validate raw JSON, then call the benchmark's original outcome functions."""
    schema = {"origin": Origin, "citation": Cited, "route": Check}[kind]
    try:
        answer = schema.model_validate_json(text)
    except ValidationError:
        answer = None
    if kind == "origin":
        return grade_origin(answer, gold["gold_iso2"], gold["sovereign_iso2"])
    if kind == "citation":
        return grade_citation(answer, gold["skill"], gold["gold_answers"],
                              gold["gold_record_ids"], gold["gold_source_urls"])
    return grade_route(answer, gold["gold_positions"])


def complete_summary(values, *, expected):
    if len(values) != expected:
        raise RuntimeError(f"Only {len(values)} of {expected} responses scored; score withheld.")
    return {"cgb_accuracy": mean(values), "cgb_n": len(values),
            "cgb_ci95_halfwidth": wilson_halfwidth(values)}


def wilson_halfwidth(values):
    """Same symmetric 95% Wilson half-width that CGB v0.1.0 reports."""
    n = len(values)
    p = mean(values)
    z = 1.96
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    span = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(mid + span - p, p - mid + span)


class CGBMetric(SampleLevelComputation):
    """Exact all-or-nothing benchmark correctness and original error taxonomy."""
    def __init__(self, kind):
        self.kind = kind

    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs):
        if doc.fewshot_samples:
            raise ValueError("CGB scores require zero-shot prompts.")
        if model_response.truncated_tokens_count < 0:
            raise RuntimeError("Input truncation status unknown; withhold benchmark score.")
        if model_response.truncated_tokens_count > 0:
            raise RuntimeError("Input was truncated or upstream flag is unverified; withhold benchmark score.")
        texts = model_response.final_text
        if len(texts) != 1 or len(model_response.text) != 1:
            raise RuntimeError("Expected exactly one completed model response; withhold score.")
        outcome = grade_response(self.kind, texts[0], doc.specific)
        correct = float(outcome == "correct")
        return {
            "cgb_accuracy": correct,
            **{f"cgb_outcome_{name}": float(outcome == name) for name in OUTCOMES[self.kind]},
        }


def make_metric(kind):
    names = ["cgb_accuracy"] + [f"cgb_outcome_{name}" for name in OUTCOMES[kind]]
    aggregators = dict.fromkeys(names, mean)
    # Lighteval explicitly supports aggregate dictionaries. Returning the Wilson
    # interval and count here avoids bootstrapping a count or a second interval.
    aggregators["cgb_accuracy"] = partial(complete_summary, expected=COUNTS[kind])
    return SampleLevelMetricGrouping(
        metric_name=names,
        higher_is_better={name: name in ("cgb_accuracy", "cgb_outcome_correct") for name in names},
        category=SamplingMethod.GENERATIVE,
        sample_level_fn=CGBMetric(kind),
        corpus_level_fn=aggregators,
    )


TASKS_TABLE = [
    LightevalTaskConfig(
        name=name,
        prompt_function=partial(format_doc, kind=kind),
        hf_repo=REPO,
        hf_subset=kind,
        hf_revision=REVISION,
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        few_shots_split=None,
        metrics=[make_metric(kind)],
        generation_size=1200,
        stop_sequence=[],
        must_remove_duplicate_docs=False,
        version=0,
    )
    for kind, name in TASK_NAMES.items()
]
