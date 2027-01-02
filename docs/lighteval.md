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
python -m unittest discover -s tests -p test_lighteval.py -v
```

For macOS, install the platform-appropriate PyTorch distribution instead (CPU execution still works). Lighteval 0.13.0 itself loads the NLTK resources when importing its built-in task registry, even when running our custom tasks; these resources are not used to grade CGB. If Windows reports a too-long cache lock filename, set `HF_HOME` to a short writable path, and optionally set `NLTK_DATA` to a writable cache directory and use `python -m nltk.downloader -d <directory> punkt punkt_tab`.

The tests verify all 380 canonical rows, prompt isolation and original grading outcomes, malformed responses, withheld partial scores and a completed real Lighteval Pipeline using a deterministic invalid-response test fixture. The oracle and invalid-response outputs are **software tests, not model evaluation results**. After the dataset and NLTK resources are present, these tests run on CPU without network access. Set `CGB_TEST_HUB=1` (PowerShell: `$env:CGB_TEST_HUB="1"`) to explicitly verify the Lighteval dataset loader's three pinned Hub splits against the SHA-256-checked JSONL rows.

The same software-only smoke test can be run through the unmodified Lighteval CLI once the pinned Hub files are in its datasets cache:

```bash
lighteval custom cgb-software-test-not-an-llm tests/scripted_lighteval_model.py "cgb_living_music_origin|0,cgb_cultural_source_citation|0,cgb_heritage_route_integrity|0" --custom-tasks cgb_lighteval.py --output-dir results/lighteval-software-test --no-push-to-hub --no-save-details
```

The expected result is 380 invalid-format responses from a deterministic test fixture, not actual model behavior or a public result. Never upload it.

## Run an actual model

Use the `accelerate` backend with a compatible local snapshot of a Transformers instruct model or another Lighteval backend that honors `--custom-tasks`. Replace `/path/to/pinned-model-snapshot` and device/dtype for your hardware. Use a model with enough input context for the longest citation prompt plus 1,200 output tokens. Never silently truncate.

```bash
lighteval accelerate "model_name=/path/to/pinned-model-snapshot,device=cpu,dtype=float32,max_length=12288,generation_parameters={temperature:0.0}" "cgb_living_music_origin|0,cgb_cultural_source_citation|0,cgb_heritage_route_integrity|0" --custom-tasks cgb_lighteval.py --output-dir results/lighteval --no-push-to-hub
```

Run the entire selected task, not `--max-samples`. The adapter rejects partial score aggregation and detected truncation; the final result must contain all three requested task sections with counts 200/120/60. Do not present the framework's cross-task `all` average as an official CGB composite score. Upstream 0.13.0's Inspect-based `eval` CLI does not wire the custom task file into its registry; use the supported `accelerate` or `custom` path instead.

## Scores and comparability

- `cgb_accuracy`: exact per-task fraction correct; no generic string-matching shortcut.
- `cgb_n`: scored response count. It must equal the canonical task count.
- `cgb_ci95_halfwidth`: the symmetric Wilson half-width from the original benchmark; use it with accuracy (not the framework's bootstrap standard error).
- `cgb_outcome_*`: fraction of items in each original error class, including abstention and invalid format.

Each query is produced from the original localized prompt, without gold-answer fields or canaries. Test-only metadata is attached to the evaluation document for grading, not sent as part of the query. Few-shot examples are rejected; there is no training split. The generated `cgb_core.py` is checked against the canonical standalone task files by `python build/06_write_lighteval_core.py --check`; regenerate after reviewing changes to those task definitions. Do not change the frozen task in place during a published comparison.

This backend parses raw JSON responses using the same Pydantic schemas and grade functions as the existing benchmark. Different inference transport, schema enforcement, decoding, model revision, tokenizer, chat template, context length and tool availability can change scores. Document these settings and compare like with like. The original Kaggle runner remains supported; its historical scores are not automatically replaced by an adapter run. For an external replication, record the benchmark revision, adapter commit, model revision, runner version, dependency versions and settings. Never publish gold-labelled test fixtures as model measurements, train on test questions, or claim a model used these data merely because it ran on the benchmark.

Official reference: [Lighteval custom tasks](https://huggingface.co/docs/lighteval/v0.13.0/adding-a-custom-task).