"""Verified local Transformers/Accelerate runner for CGB, pinned to Lighteval 0.13.0.

Upstream 0.13.0's padded generation reports input truncation in characters,
not tokens. Do not disable the benchmark's fail-closed metric: independently
verify the *actual token IDs* for every response before clearing that flag.
"""
import argparse
import hashlib
import json
from dataclasses import replace
from importlib.metadata import version
import logging
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch
from accelerate import Accelerator
from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.model_input import GenerationParameters
from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters
from transformers import AutoModelForCausalLM

from cgb_lighteval import COUNTS, TASK_NAMES
from get_data import REVISION, SHA256

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)
PINNED_LIGHTEVAL = "0.13.0"


class LocalModelConfig(TransformersModelConfig):
    """A local snapshot has no verified Hub SHA. Don't query the Hub for one."""

    def get_model_sha(self):
        return ""


def verify_generation_inputs(expected_inputs, responses, pad_token_id):
    """Only suppress the upstream flag after proving exact, untruncated input."""
    if len(responses) != len(expected_inputs):
        raise RuntimeError("Missing or extra model responses; score withheld.")
    verified = []
    for index, (expected, response) in enumerate(zip(expected_inputs, responses)):
        actual = response.input_tokens
        padding = response.padded_tokens_count
        if not isinstance(padding, int) or not 0 <= padding <= len(actual):
            raise RuntimeError(f"Invalid input padding metadata at response {index}; score withheld.")
        # Lighteval's padded Transformers tokenizer uses LEFT padding. A real
        # EOS token may also be present inside the input, so strip by exact count,
        # never by indiscriminately stripping all EOS/pad IDs.
        if any(token != pad_token_id for token in actual[:padding]) or actual[padding:] != expected:
            raise RuntimeError(f"Input IDs incomplete or changed at response {index}; score withheld.")
        verified.append(replace(response, truncated_tokens_count=0))
    return verified


class VerifiedTransformersModel(TransformersModel):
    """Use the existing Lighteval padded generation path with strict token proof."""

    def greedy_until(self, docs):
        if version("lighteval") != PINNED_LIGHTEVAL:
            raise RuntimeError("Revalidate the token-proof wrapper for this Lighteval version.")
        if self.continuous_batching or self.accelerator is None or self.accelerator.num_processes != 1:
            raise RuntimeError("Verified runner requires the single-process padded Transformers backend.")
        if self.tokenizer.padding_side != "left" or self.tokenizer.pad_token_id is None:
            raise RuntimeError("Unknown tokenizer padding contract; score withheld.")
        if self.generation_config_dict.get("max_new_tokens") is not None:
            raise RuntimeError("Do not override the frozen per-task generation budget.")
        expected = []
        for doc in docs:
            if doc.fewshot_samples or doc.num_samples != 1 or not doc.generation_size:
                raise RuntimeError("Expected one zero-shot generation with explicit token budget.")
            rendered = self.prompt_manager.prepare_prompt(doc)
            ids = self.tokenizer(
                rendered, truncation=False, padding=False, add_special_tokens=self.add_special_tokens
            )["input_ids"]
            if not ids or len(ids) + doc.generation_size > self.max_length:
                raise RuntimeError(
                    f"Context insufficient for item {doc.id}: {len(ids)} input + "
                    f"{doc.generation_size} output tokens > context {self.max_length}; score withheld."
                )
            expected.append(ids)
        # No cached responses: use precisely the pinned upstream padded generation.
        responses = self._padded_greedy_until(docs)
        verified = verify_generation_inputs(expected, responses, self.tokenizer.pad_token_id)
        corrected = sum(response.truncated_tokens_count != 0 for response in responses)
        LOG.info("Verified exact input IDs for %d responses; corrected %d upstream truncation flags.",
                 len(verified), corrected)
        return verified


def load_local_model(path, *, label, cache_dir, device="cpu", dtype="float32", max_length=None, batch_size=1):
    """Load only a caller-selected, existing local model snapshot; no remote code."""
    path = Path(path).resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Provide a local Transformers checkpoint directory.")
    if version("lighteval") != PINNED_LIGHTEVAL:
        raise RuntimeError("Install the pinned requirements-lighteval.txt.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    accelerator = Accelerator(cpu=device == "cpu")
    if accelerator.num_processes != 1 or accelerator.device.type != device:
        raise RuntimeError("Use a single process on the requested CPU or CUDA device.")
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, dtype=getattr(torch, dtype)
    )
    # A caller may reduce context but may not silently extend native model limits.
    text_config = model.config.get_text_config()
    native = next((getattr(text_config, field) for field in
                   ("n_positions", "max_position_embeddings", "n_ctx") if getattr(text_config, field, None)), None)
    if max_length is not None and native is not None and max_length > native:
        raise ValueError(f"Requested context {max_length} exceeds native model context {native}.")
    safe_label = re.sub(r"[^a-zA-Z0-9_.-]+", "-", label)
    if not re.search(r"[a-zA-Z0-9]", safe_label):
        raise ValueError("A nonempty model identity label is required.")
    config = LocalModelConfig(
        model_name=safe_label,
        tokenizer=str(path),
        cache_dir=str(cache_dir),
        device=device,
        dtype=dtype,
        max_length=max_length,
        batch_size=batch_size,
        model_parallel=False,
        continuous_batching=False,
        trust_remote_code=False,
        generation_parameters=GenerationParameters(temperature=0),
    )
    return VerifiedTransformersModel.from_model(model=model, config=config, accelerator=accelerator)


def verify_dataset_rows(pipeline, kinds, directory=ROOT / "data"):
    """Reject stale/fallback cached datasets even if they have the right row count."""
    for kind in kinds:
        name = f"{kind}.jsonl"
        path = directory / name
        if not path.is_file():
            raise RuntimeError("Run python get_data.py to verify the frozen release before evaluation.")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256[name]:
            raise RuntimeError(f"Noncanonical released question file {name}; score withheld.")
        expected = [json.loads(line) for line in raw.splitlines() if line]
        task = pipeline.tasks_dict[f"{TASK_NAMES[kind]}|0"]
        actual = list(task.dataset["test"])
        if task.dataset_revision != REVISION or len(expected) != COUNTS[kind] or actual != expected:
            raise RuntimeError(f"Loaded {kind} split differs from frozen release; score withheld.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="existing local model/tokenizer snapshot")
    parser.add_argument("--model-label", required=True, help="model identity and pinned revision for local results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--task", choices=tuple(TASK_NAMES), action="append")
    parser.add_argument("--keep-reasoning-tags", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "lighteval")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.max_length is not None and args.max_length < 1):
        parser.error("Context length and batch size must be positive.")
    if not re.search(r"[a-zA-Z0-9]", args.model_label):
        parser.error("Provide a nonempty model identity label.")
    tasks = tuple(dict.fromkeys(args.task or TASK_NAMES))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    with TemporaryDirectory(dir=output) as cache:
        model = load_local_model(
            args.model, label=args.model_label, cache_dir=cache, device=args.device,
            dtype=args.dtype, max_length=args.max_length, batch_size=args.batch_size
        )
        tracker = EvaluationTracker(output_dir=str(output), save_details=False, push_to_hub=False)
        pipeline = Pipeline(
            tasks=",".join(f"{TASK_NAMES[kind]}|0" for kind in tasks),
            pipeline_parameters=PipelineParameters(
                launcher_type=ParallelismManager.CUSTOM,
                custom_tasks_directory=str(ROOT / "cgb_lighteval.py"),
                remove_reasoning_tags=not args.keep_reasoning_tags,
            ),
            evaluation_tracker=tracker,
            model=model,
        )
        verify_dataset_rows(pipeline, tasks)
        pipeline.evaluate()
        actual = pipeline.get_results()["results"]
        for kind in tasks:
            if actual.get(f"{TASK_NAMES[kind]}:0", {}).get("cgb_n") != COUNTS[kind]:
                raise RuntimeError(f"Missing complete {kind} result; score withheld.")
        pipeline.show_results()
        pipeline.save_and_push_results()  # tracker is configured for local-only output


if __name__ == "__main__":
    main()
