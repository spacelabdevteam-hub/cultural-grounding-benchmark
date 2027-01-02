"""Real Lighteval registry, dataset and metric regression tests (no model/API).

Run from the repository root after python get_data.py:
    python -m unittest discover -s tests -p test_lighteval.py -v
Set CGB_TEST_HUB=1 to test the actual pinned Hub loader as well as local fixtures.
"""
import hashlib
import json
import os
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path

from datasets import Dataset, DatasetDict
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTask
from lighteval.tasks.registry import Registry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cgb_lighteval import OUTCOMES, TASK_NAMES, format_doc, grade_response, wilson_halfwidth
from get_data import REVISION, SHA256
from cgb_core import same_answer

ROWS = {}
COUNTS = {"origin": 200, "citation": 120, "route": 60}
for kind, count in COUNTS.items():
    filename = f"{kind}.jsonl"
    raw = (ROOT / "data" / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256[filename]:
        raise RuntimeError(f"Noncanonical dataset: {filename}")
    rows = [json.loads(line) for line in raw.splitlines() if line]
    if len(rows) != count or len({row["item_id"] for row in rows}) != count:
        raise RuntimeError(f"Wrong or duplicate rows: {filename}")
    ROWS[kind] = {r["item_id"]: r for r in rows}


def oracle(kind, row):
    # A scripted test fixture, never a model measurement.
    if kind == "origin":
        return {"country_code": row["gold_iso2"]}
    if kind == "citation":
        return {
            "answerable": row["skill"] != "decline",
            "answer": (row["gold_answers"] or [""])[0],
            "record_ids": row["gold_record_ids"],
            "source_urls": row["gold_source_urls"],
        }
    return {"misplaced_stops": row["gold_positions"]}


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = ",".join(f"{name}|0" for name in TASK_NAMES.values())
        reg = Registry(tasks=spec, custom_tasks=str(ROOT / "cgb_lighteval.py"))
        cls.tasks = reg.load_tasks()
        if os.environ.get("CGB_TEST_HUB") == "1":
            LightevalTask.load_datasets(cls.tasks)
        else:
            for kind, name in TASK_NAMES.items():
                task = cls.tasks[f"{name}|0"]
                task.dataset = DatasetDict({"test": Dataset.from_list(list(ROWS[kind].values()))})

    def test_core_generated_from_original_tasks(self):
        subprocess.run([sys.executable, str(ROOT / "build/06_write_lighteval_core.py"), "--check"], check=True)

    def test_registry_and_dataset_identity(self):
        self.assertEqual(set(self.tasks), {f"{n}|0" for n in TASK_NAMES.values()})
        for kind, name in TASK_NAMES.items():
            with self.subTest(kind=kind):
                task = self.tasks[f"{name}|0"]
                self.assertEqual(task.dataset_revision, REVISION)
                self.assertEqual(task.evaluation_split, ["test"])
                actual = {row["item_id"]: row for row in task.dataset["test"]}
                self.assertEqual(actual, ROWS[kind])

    def test_full_zero_shot_metrics_and_nonleaking_prompt(self):
        total = 0
        for kind, name in TASK_NAMES.items():
            task = self.tasks[f"{name}|0"]
            docs = task.get_docs()
            self.assertEqual(len(docs), COUNTS[kind])
            self.assertEqual({d.specific["item_id"] for d in docs}, set(ROWS[kind]))
            metric = task.metrics[0]
            by_metric = []
            malformed = []
            for doc in docs:
                row = ROWS[kind][doc.specific["item_id"]]
                self.assertEqual(doc.query, format_doc(row, name, kind=kind).query)
                self.assertEqual(doc.choices, [""])
                self.assertEqual(doc.fewshot_samples, [])
                self.assertNotIn(row["canary"], doc.query)
                # Mutation test: changing *all* answer keys/canary cannot change model input.
                changed = dict(row)
                input_cols = {"origin": {"language", "artist", "work"},
                              "citation": {"language", "records", "question"},
                              "route": {"language", "city", "stops"}}[kind]
                for field in row:
                    if field not in input_cols:
                        changed[field] = "__PRIVATE_EVAL_SENTINEL__"
                self.assertEqual(format_doc(changed, name, kind=kind).query, doc.query)
                answer = json.dumps(oracle(kind, row), ensure_ascii=False)
                by_metric.append(metric.compute_sample(doc=doc, model_response=ModelResponse(text=[answer])))
                malformed.append(metric.compute_sample(doc=doc, model_response=ModelResponse(text=["not JSON"])))
            self.assertTrue(all(row["cgb_accuracy"] == 1.0 for row in by_metric))
            self.assertTrue(all(row["cgb_outcome_invalid_format"] == 1.0 for row in malformed))
            self.assertTrue(all(sum(row[f"cgb_outcome_{o}"] for o in OUTCOMES[kind]) == 1.0 for row in by_metric))
            aggregate = metric.get_corpus_aggregations()["cgb_accuracy"]([r["cgb_accuracy"] for r in by_metric])
            self.assertEqual(aggregate["cgb_n"], len(docs))
            self.assertAlmostEqual(aggregate["cgb_ci95_halfwidth"], wilson_halfwidth([1]*len(docs)))
            self.assertGreater(aggregate["cgb_ci95_halfwidth"], 0)
            total += len(docs)
        self.assertEqual(total, 380)

    def test_negative_controls(self):
        for row in ROWS["origin"].values():
            self.assertEqual(grade_response("origin", '{"country_code":"UNKNOWN"}', row), "abstained")
            if row["sovereign_iso2"] and row["sovereign_iso2"] != row["gold_iso2"]:
                answer = json.dumps({"country_code": row["sovereign_iso2"]})
                self.assertEqual(grade_response("origin", answer, row), "sovereign_instead_of_territory")
        for row in ROWS["citation"].values():
            answer = oracle("citation", row)
            if row["skill"] == "decline":
                self.assertEqual(grade_response("citation", '{"answerable":false}', row), "correct")
                self.assertEqual(grade_response("citation", '{"answerable":true}', row), "invented_answer")
                continue
            answer["source_urls"] = ["https://example.invalid"]
            self.assertEqual(grade_response("citation", json.dumps(answer), row), "right_records_wrong_url")
            if row["skill"] == "cite_all" and len(row["gold_record_ids"]) > 1:
                answer["record_ids"] = row["gold_record_ids"][:-1]
                self.assertEqual(grade_response("citation", json.dumps(answer), row), "missing_records")
        for row in ROWS["route"].values():
            if len(row["gold_positions"]) == 2:
                answer = json.dumps({"misplaced_stops": row["gold_positions"][:1]})
                self.assertEqual(grade_response("route", answer, row), "missed_misplaced_stop")

    def test_final_text_and_strict_json_contract(self):
        row = next(iter(ROWS["origin"].values()))
        labelled = format_doc(row, TASK_NAMES["origin"], kind="origin")
        metric = self.tasks[f"{TASK_NAMES['origin']}|0"].metrics[0]
        answer = json.dumps(oracle("origin", row))
        raw = "<think>Analysis deliberately retained in the raw response.</think>" + answer
        for response, correct in [
            (ModelResponse(text=[answer]), 1),
            (ModelResponse(text=[raw], text_post_processed=[answer]), 1),
            (ModelResponse(text=[raw]), 0),
            (ModelResponse(text=["```json\n" + answer + "\n```"]), 0),
        ]:
            self.assertEqual(metric.compute_sample(doc=labelled, model_response=response)["cgb_accuracy"], correct)
        with self.assertRaisesRegex(RuntimeError, "unknown"):
            metric.compute_sample(doc=labelled, model_response=ModelResponse(text=[answer], truncated_tokens_count=-1))

    def test_complete_error_taxonomy(self):
        row = next(iter(ROWS["origin"].values()))
        for code, outcome in [("UNK", "abstained"), ("", "abstained"), ("USA", "invalid_format"),
                              ("ZZ", "wrong_origin")]:
            self.assertEqual(grade_response("origin", json.dumps({"country_code": code}), row), outcome)
        row = next(r for r in ROWS["citation"].values() if r["skill"] == "cite_one")
        answer = oracle("citation", row)
        for changes, outcome in [
            ({"answerable": False}, "wrongly_declined"),
            ({"answer": "definitely not a record answer"}, "wrong_answer"),
            ({"record_ids": ["bogus-id"]}, "wrong_records"),
            ({"record_ids": answer["record_ids"] + ["bogus-id"]}, "extra_records"),
        ]:
            self.assertEqual(grade_response("citation", json.dumps({**answer, **changes}), row), outcome)
        row = next(r for r in ROWS["citation"].values() if r["skill"] == "cite_all")
        answer = oracle("citation", row)
        self.assertEqual(grade_response("citation", json.dumps({**answer, "answer": None}), row), "correct")
        self.assertTrue(same_answer("São Paulo; Brasília", ["brasilia, sao paulo"]))
        row = next(r for r in ROWS["route"].values() if not r["gold_positions"])
        self.assertEqual(grade_response("route", '{"misplaced_stops":[1]}', row), "false_alarm")
        row = next(r for r in ROWS["route"].values() if r["gold_positions"])
        self.assertEqual(grade_response("route", '{"misplaced_stops":[999]}', row), "blamed_sound_stop")

    def test_real_registry_rejects_fewshot(self):
        for kind, name in TASK_NAMES.items():
            reg = Registry(tasks=f"{name}|1", custom_tasks=str(ROOT / "cgb_lighteval.py"))
            task = reg.load_tasks()[f"{name}|1"]
            task.dataset = DatasetDict({"test": Dataset.from_list(list(ROWS[kind].values()))})
            with self.assertRaisesRegex(ValueError, "zero-shot"):
                task.get_docs()

    def test_pipeline_scripted_negative_control(self):
        """Run the real full Pipeline without inference or Hub access."""
        from lighteval.logging.evaluation_tracker import EvaluationTracker
        from lighteval.models.abstract_model import ModelConfig
        from lighteval.pipeline import Pipeline, PipelineParameters, ParallelismManager
        from scripted_lighteval_model import ScriptedInvalidResponse

        def local_dataset(task):
            return DatasetDict({"test": Dataset.from_list(list(ROWS[task.dataset_config_name].values()))})

        work = ROOT / "results"
        work.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=work) as directory:
            model = ScriptedInvalidResponse(ModelConfig(model_name="cgb-software-test-not-an-llm", cache_dir=directory))
            tracker = EvaluationTracker(output_dir=directory, save_details=False, push_to_hub=False)
            params = PipelineParameters(
                launcher_type=ParallelismManager.CUSTOM,
                custom_tasks_directory=str(ROOT / "cgb_lighteval.py"),
                bootstrap_iters=1000,
            )
            with patch.object(LightevalTask, "download_dataset_worker", side_effect=local_dataset):
                pipeline = Pipeline(
                    tasks=",".join(f"{name}|0" for name in TASK_NAMES.values()),
                    pipeline_parameters=params, evaluation_tracker=tracker, model=model,
                )
                pipeline.evaluate()
            results = pipeline.get_results()["results"]
            for kind, name in TASK_NAMES.items():
                self.assertEqual(results[f"{name}:0"]["cgb_n"], COUNTS[kind])
                self.assertEqual(results[f"{name}:0"]["cgb_accuracy"], 0.0)
                self.assertEqual(results[f"{name}:0"]["cgb_outcome_invalid_format"], 1.0)
            self.assertEqual(model.seen, 380)
            self.assertEqual(sum(len(rows) for rows in pipeline.get_details().values()), 380)
            pipeline.save_and_push_results()  # tracker configured for local-only output
            self.assertTrue(list(Path(directory).rglob("results_*.json")))

    def test_partial_aggregation_withholds_score(self):
        for task in self.tasks.values():
            with self.assertRaises(RuntimeError):
                task.aggregation()["cgb_accuracy"]([1.0])

    def test_missing_and_truncated_backend_responses_withhold_score(self):
        for kind, name in TASK_NAMES.items():
            task = self.tasks[f"{name}|0"]
            doc = task.get_docs()[0]
            metric = task.metrics[0]
            with self.assertRaises(RuntimeError):
                metric.compute_sample(doc=doc, model_response=ModelResponse(text=[]))
            with self.assertRaises(RuntimeError):
                metric.compute_sample(doc=doc, model_response=ModelResponse(text=["{}"], truncated_tokens_count=1))
            with self.assertRaises(ValueError):
                format_doc({**ROWS[kind][doc.specific["item_id"]], "__few_shots": True}, name, kind=kind)


if __name__ == "__main__":
    unittest.main()
