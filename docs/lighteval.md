# Evaluate the Cultural Grounding Benchmark with Lighteval

This optional adapter evaluates the same **v0.1.0 test set** through Hugging Face Lighteval. It does not train a model, change the original Kaggle tasks or modify the benchmark's answers. The data repository is [spacejourney/cultural-grounding-benchmark](https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark), fixed to commit `5a05dce8334f25bf7964016bc83c4bc86bd3a411` (all three raw JSONL files have the release SHA-256 hashes in `get_data.py`).

| Task ID | Test items | Checks |
| --- | ---: | --- |
| `cgb_living_music_origin\|0` | 200 | Country/territory, abstention and invalid formats |
| `cgb_cultural_source_citation\|0` | 120 | Complete evidence record IDs and source URLs, correct refusal |
| `cgb_heritage_route_integrity\|0` | 60 | Exact set of misplaced stops |

## Setup

Use an isolated Python 3.12 virtual environment. Install the CPU Torch wheel first if you only need the software tests; this does not download a model.

```bash
python -m venv .venv-cgb
# Linux/macOS
source .venv-cgb/bin/activate
# Windows PowerShell instead: .\.venv-cgb\Scripts\Activate.ps1
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lighteval.txt
python -m nltk.downloader punkt punkt_tab
python get_data.py
python -m unittest discover -s tests -p "test_lighteval*.py" -v
```

For macOS, install the platform-appropriate PyTorch distribution instead (CPU execution still works). Lighteval 0.13.0 itself loads the NLTK resources when importing its built-in task registry, even when running our custom tasks; these resources are not used to grade CGB. If Windows reports a too-long cache lock filename, set `HF_HOME` to a short writable path, and optionally set `NLTK_DATA` to a writable cache directory and use `python -m nltk.downloader -d <directory> punkt punkt_tab`.

The tests verify all 380 canonical rows, prompt isolation, the complete error taxonomy, reasoning-tag processing, few-shot rejection, withheld partial scores and a completed real Lighteval Pipeline using a deterministic invalid-response test fixture. They also execute real Transformers/Accelerate generation on a tiny randomly initialized local CPU checkpoint to regress the upstream truncation bug and verify actual token IDs. With CGB_TEST_HUB=1, the suite additionally runs the full verified CLI across all 380 canonical prompts using a locally initialized zero-weight EOS fixture; those outputs are discarded software checks. The oracle, invalid-response fixture, and random-weight toy checkpoint are **software tests, not model evaluation results**. After the dataset and NLTK resources are present, these tests run on CPU without network access. Set `CGB_TEST_HUB=1` (PowerShell: `$env:CGB_TEST_HUB="1"`) to explicitly verify the Lighteval dataset loader's three pinned Hub splits against the SHA-256-checked JSONL rows.

The same software-only smoke test can be run through the unmodified Lighteval CLI once the pinned Hub files are in its datasets cache:

```bash
lighteval custom cgb-software-test-not-an-llm tests/scripted_lighteval_model.py "cgb_living_music_origin|0,cgb_cultural_source_citation|0,cgb_heritage_route_integrity|0" --custom-tasks cgb_lighteval.py --output-dir results/lighteval-software-test --no-push-to-hub --no-save-details
```

The expected result is 380 invalid-format responses from a deterministic test fixture, not actual model behavior or a public result. Never upload it.

## Run an actual model

Use the **verified local Transformers/Accelerate runner** for a compatible local instruct-model snapshot. The runner uses Lighteval's genuine padded generation implementation, not a new inference engine. Replace the model path and label with the actual pinned snapshot and revision. CPU float32 is the conservative default; a single CUDA device can be selected explicitly. The model must have room for the longest prompt (15,203 characters before rendering) plus 1,200 output tokens. The exact token count depends on the actual chat template and tokenizer.

```bash
python run_lighteval_transformers.py --model /path/to/pinned-model-snapshot --model-label MODEL-REVISION --device cpu --dtype float32 --batch-size 1 --output-dir results/lighteval
```

The native context limit is detected from model config; `--max-length` can reduce it, not silently extend a known limit. By default all 380 records are evaluated; `--task origin`, `--task citation`, or `--task route` selects a whole task. An existing local model checkpoint and the canonical JSONL files from `python get_data.py` are required. Before generation, the runner verifies the local SHA-256 locks and compares every row against the loaded pinned Hub partitions (including offline caches). It never downloads model weights or loads remote model code. Output is local-only.

**Why not vanilla `lighteval accelerate`?** Lighteval 0.13.0 incorrectly reports the number of truncated tokens by subtracting token length from the number of characters in the prompt on its padded Transformers path. Trusting this counter breaks even complete prompts; ignoring positive counts would hide real evidence loss. The verified runner preflights the actual fully rendered token IDs and generation reserve, runs the existing single-process padded generator without cached responses, compares the actual returned IDs against the untruncated input with only verified left padding removed, and clears the erroneous flag only after exact identity. Missing responses, unknown padding, changed/truncated IDs or insufficient context stop scoring. Its raw metric still rejects both positive unverified truncation counts and negative unknown sentinels. This adapter does not certify stock `accelerate`, continuous batching, multi-process, VLM/Nanotron/endpoint or other untested inference paths. Do not bypass the guard.

Run the entire selected task, not `--max-samples`. The adapter rejects partial score aggregation and detected truncation; the runner additionally validates the count of each requested task before saving. For a full benchmark, counts must be 200/120/60. Do not present the framework's cross-task `all` average as an official CGB composite score. Upstream 0.13.0's Inspect-based `eval` CLI does not wire the custom task file into its registry. The supported software-only custom CLI command above remains available. This runner uses `save_details=False`; the stock Lighteval `--save-details` flag has a separate Windows filename issue involving the `|` in a task key.

## Scores and comparability

- `cgb_accuracy`: exact per-task fraction correct; no generic string-matching shortcut.
- `cgb_n`: scored response count. It must equal the canonical task count.
- `cgb_ci95_halfwidth`: the symmetric Wilson half-width from the original benchmark; use it with accuracy (not the framework's bootstrap standard error).
- `cgb_outcome_*`: fraction of items in each original error class, including abstention and invalid format.

Each query is produced from the original localized prompt, without gold-answer fields or canaries. Subgroup metadata (e.g. region/documentation, citation subtype, city/misplaced count) is preserved separately for error analysis. Test-only metadata is attached to the evaluation document for grading, not sent as part of the query. Few-shot examples are rejected; there is no training split. Lighteval may still print its generic warning about using evaluation data to build examples; the CGB task formatter explicitly fails when asked to construct any few-shot example. The generated `cgb_core.py` is checked against the canonical standalone task files by `python build/06_write_lighteval_core.py --check`; regenerate after reviewing changes to those task definitions. Do not change the frozen task in place during a published comparison.

This backend parses strict JSON from Lighteval's `ModelResponse.final_text` using the same Pydantic schemas and grading functions as the original benchmark. The default framework post-processing removes its configured reasoning tags (e.g. `<think>...</think>`); use `--keep-reasoning-tags` on the verified runner to grade raw output, or the stock custom CLI's `--no-remove-reasoning-tags` for that software/testing path. No Markdown fence extraction or JSON repair is performed. A model that wraps JSON in Markdown fences is an `invalid_format` outcome, whereas structured-output providers in the Kaggle runner may enforce the schema. Always compare `cgb_outcome_invalid_format` and record reasoning-tag/structured-output settings before interpreting cross-runner scores. Different inference transport, schema enforcement, decoding, model revision, tokenizer, chat template, context length and tool availability can change scores. Document these settings and compare like with like. The original Kaggle runner remains supported; its historical scores are not automatically replaced by an adapter run. For an external replication, record the benchmark revision, adapter commit, model revision, runner version, dependency versions and settings. Never publish gold-labelled test fixtures as model measurements, train on test questions, or claim a model used these data merely because it ran on the benchmark.

Official reference: [Lighteval custom tasks](https://huggingface.co/docs/lighteval/v0.13.0/adding-a-custom-task).