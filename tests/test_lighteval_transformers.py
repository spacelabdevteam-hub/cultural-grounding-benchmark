"""Test actual Lighteval Transformers/Accelerate inference on tiny random CPU weights.

This is a software plumbing test: no trained model, no public score, no network,
no invocation of model services. The fixture intentionally uses short outputs.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, GPT2Config, PreTrainedTokenizerFast
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cgb_lighteval import CGBMetric
from run_lighteval_transformers import load_local_model, verify_generation_inputs


def tiny_checkpoint(path, context_size=64, zero_weights=False):
    """An ephemeral randomly initialized model, not a measure of intelligence."""
    vocab = {"<eos>": 0, "<unk>": 1, "alpha": 2, "beta": 3, "gamma": 4, "delta": 5}
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>", pad_token="<eos>"
    )
    tokenizer.save_pretrained(path)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(GPT2Config(
        vocab_size=len(vocab), n_layer=1, n_head=1, n_embd=8,
        n_positions=context_size, n_ctx=context_size, bos_token_id=0, eos_token_id=0, pad_token_id=0,
    ))
    if zero_weights:
        # Deterministic EOS on a greedy tie at token 0; not a trained model.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
    model.save_pretrained(path)


def doc(query, ix):
    return Doc(
        query=query, choices=[""], gold_index=0, id=str(ix),
        task_name="cgb_software_fixture|0", generation_size=2, stop_sequences=[],
        specific={"gold_iso2": "CO", "sovereign_iso2": ""},
    )


class TransformersRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = ROOT / "results"
        work.mkdir(exist_ok=True)
        cls.temp = TemporaryDirectory(dir=work)
        path = Path(cls.temp.name) / "tiny-random-checkpoint"
        tiny_checkpoint(path)
        cls.backend = load_local_model(
            path, label="cgb-random-fixture-not-a-real-eval", cache_dir=Path(cls.temp.name) / "cache",
            device="cpu", batch_size=2, max_length=64,
        )

    @classmethod
    def tearDownClass(cls):
        cls.backend.cleanup()
        cls.temp.cleanup()

    def test_upstream_false_truncation_and_verified_real_backend(self):
        docs = [doc("alpha beta gamma delta", 0), doc("alpha beta", 1)]
        raw = self.backend._padded_greedy_until(docs)
        self.assertEqual(len(raw), 2)
        self.assertTrue(any(r.truncated_tokens_count > 0 for r in raw))
        self.assertTrue(any(r.padded_tokens_count > 0 for r in raw))
        with self.assertRaises(RuntimeError):
            CGBMetric("origin").compute(docs[0], raw[0])
        checked = self.backend.greedy_until(docs)
        self.assertEqual(len(checked), 2)
        for item, result in zip(docs, checked):
            self.assertEqual(result.truncated_tokens_count, 0)
            self.assertEqual(len(result.text), 1)
            # Only assert software contract; never claim a score for random weights.
            self.assertIn("cgb_accuracy", CGBMetric("origin").compute(item, result))

    def test_true_over_budget_blocks_generation(self):
        long = doc(" ".join(["alpha"] * 64), 2)
        with patch.object(self.backend, "_padded_greedy_until", side_effect=AssertionError("must not generate")):
            with self.assertRaisesRegex(RuntimeError, "Context insufficient"):
                self.backend.greedy_until([long])

    @unittest.skipUnless(os.environ.get("CGB_TEST_HUB") == "1",
                         "Full runner smoke uses the pinned Hub splits cached by the registry test.")
    def test_real_guarded_runner_cli_all_380(self):
        """Actual full CLI entry: local zero-weight fixture, no model-quality claim."""
        path = Path(self.temp.name) / "zero-weights-all-380"
        output = Path(self.temp.name) / "cli"
        tiny_checkpoint(path, context_size=8192, zero_weights=True)
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                   HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        run = subprocess.run(
            [sys.executable, str(ROOT / "run_lighteval_transformers.py"), "--model", str(path),
             "--model-label", "cgb-zero-weights-fixture-not-a-model", "--device", "cpu",
             "--batch-size", "4", "--max-length", "8192", "--output-dir", str(output)],
            cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("Verified exact input IDs for 380 responses", run.stderr)
        files = list(output.rglob("results_*.json"))
        self.assertEqual(len(files), 1)
        saved = json.loads(files[0].read_text(encoding="utf8"))
        counts = {
            name: saved["results"][name]["cgb_n"] for name in saved["results"] if name.startswith("cgb_")
        }
        self.assertEqual(set(counts.values()), {200, 120, 60})

    def test_exact_token_proof_rejects_corruption_padding_and_missing(self):
        expected = [[2, 0, 3]]
        okay = ModelResponse(input_tokens=[0, 2, 0, 3], padded_tokens_count=1,
                             truncated_tokens_count=42, text=["{}"])
        self.assertEqual(verify_generation_inputs(expected, [okay], 0)[0].truncated_tokens_count, 0)
        self.assertEqual(okay.truncated_tokens_count, 42)  # original evidence not mutated
        bad = [
            ModelResponse(input_tokens=[0, 0, 3], padded_tokens_count=1),
            ModelResponse(input_tokens=[2, 0, 3], padded_tokens_count=1),
            ModelResponse(input_tokens=[2, 0, 3], padded_tokens_count=-1),
            ModelResponse(input_tokens=[], padded_tokens_count=0),
        ]
        for response in bad:
            with self.subTest(response=response):
                with self.assertRaisesRegex(RuntimeError, "score withheld"):
                    verify_generation_inputs(expected, [response], 0)
        with self.assertRaises(RuntimeError):
            verify_generation_inputs(expected, [], 0)


if __name__ == "__main__":
    unittest.main()
