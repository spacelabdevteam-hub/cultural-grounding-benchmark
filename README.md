# Cultural Grounding Benchmark

🏆 **Live Interactive Leaderboard Space (Gradio 5 + MCP):** [spacejourney/cultural-grounding-leaderboard](https://huggingface.co/spaces/spacejourney/cultural-grounding-leaderboard) · 📈 **[Kaggle 12-LLM EDA Notebook](https://www.kaggle.com/code/spacelabteam/cultural-grounding-benchmark-12-llm-eda)**

The Cultural Grounding Benchmark is a set of 380 questions in Spanish, English and Portuguese that tests whether AI models know where music artists come from, cite the records they are given, and notice heritage stops placed in the wrong city. [Space Journey](https://spacejourney.app) builds it from its open music, radio and travel records. Version 0.1.0 is a pilot.

This repository holds the code, the automatic checks and the corrections. **The questions, the correct answers and the full results are on [Hugging Face](https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark).**

[Español](#en-español) · [Português](#em-português)

## What does it measure?

| Test | The model must | Items |
|---|---|---|
| **Living Music Origin** | Name the country or territory of an artist from memory, or say it does not know | 200 artists |
| **Cultural Source Citation** | Answer from the records supplied, cite every record and URL that supports the answer and no others, and decline when the answer is not there | 120 questions |
| **Heritage Route Integrity** | Check a city route before publication and find the zero, one or two stops that belong to another city | 60 routes |

An item is right or wrong; there is no partial credit. The kinds of failure are reported apart, because a wrong country stated as fact is worse for a traveller than "I do not know".

## What did the pilot find?

The four findings below describe the original 12-model cohort. The table also includes later local runs on the same 380 questions. Qwen3 8B correctly identified 75 artists’ origins, cited the supplied records correctly in 48 cases and verified 40 routes. Citation here measures use of supplied evidence. It does not measure spontaneous brand mentions.

- **Models that lack an answer behave very differently.** Four of the twelve never stated a wrong country as fact. Gemma 4 31B did so for 30.5% of the artists (Gemma 4 26B A4B lowered that to 23.0%). Claude Haiku 5.5 knew fewer artists than Gemma, but said it did not know for 43.5% and was wrong for 4%.
- **Citing one record is nearly solved; citing all of them is not.** Models scored 93.3% to 100% when one record was enough, and 56.1% to 100% when the answer needed the complete set.
- **Every model declined when the records did not hold the answer.** All twelve did so on the 24 questions of that kind.
- **The route test is too easy for the strongest models.** Eight of the twelve reached 100% (including the open-weight Gemma 4 26B A4B).

Score = share of items answered correctly, with its 95% interval in brackets. One run per model. See the [release history](CHANGELOG.md) for dates. Differences smaller than the intervals are not a ranking.

| Model | Living Music Origin | Cultural Source Citation | Heritage Route Integrity | Measured on | Reasoning |
|---|---|---|---|---|---|
| gpt-6.3-astra | 99.0% (96-100) | 100.0% (97-100) | 100.0% (94-100) | Space Journey, ChatGPT subscription | medium |
| gemini-3.8-flash | 100.0% (98-100) | 98.3% (94-100) | 100.0% (94-100) | Kaggle | model default |
| claude-opus-5-6 | 95.5% (92-98) | 100.0% (97-100) | 100.0% (94-100) | Space Journey, Claude subscription | medium |
| claude-sonnet-5-6 | 94.0% (90-97) | 100.0% (97-100) | 100.0% (94-100) | Space Journey, Claude subscription | medium |
| grok-4.7 | 85.0% (79-89) | 97.5% (93-99) | 100.0% (94-100) | Kaggle | model default |
| deepseek-flash | 93.5% (89-96) | 90.0% (83-94) | 95.0% (86-98) | Space Journey, DeepSeek API | off |
| gpt-6-luna | 93.5% (89-96) | 81.7% (74-88) | 100.0% (94-100) | Space Journey, ChatGPT subscription | medium |
| gemma-4-26b-a4b-it | 68.0% (61-74) | 100.0% (97-100) | 100.0% (94-100) | Kaggle | model default |
| deepseek-v4-pro | 95.0% (91-97) | 75.8% (67-83) | 96.7% (89-99) | Space Journey, DeepSeek API | off |
| gemma-4-31b-it | 64.5% (58-71) | 100.0% (97-100) | 88.3% (78-94) | Kaggle | model default |
| claude-haiku-5-5 | 52.5% (46-59) | 100.0% (97-100) | 100.0% (94-100) | Space Journey, Claude subscription | medium |
| gpt-oss-120b | 48.0% (41-55) | 87.5% (80-92) | 88.3% (78-94) | Kaggle | model default |
| [qwen3:8b](https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark/tree/d7dd59d2dbf2bcfc68a4b6d6093f05e2eab94a73/results/qwen3-8b) | 37.5% (31%–44%) | 40.0% (32%–49%) | 66.7% (54%–77%) | Ollama local | off |

**Where each model was measured.** Rows marked Kaggle ran inside Kaggle. Space Journey ran rows marked Ollama locally and used its own accounts for the other providers, with the same questions and the same scoring code: Claude and GPT through the Claude Code and Codex apps on its subscriptions, with every tool turned off, and DeepSeek through its API. An app can add instructions of its own and reasoning settings differ, so the same model may score differently elsewhere. Compare rows with the same conditions first.

## How were the correct answers established?

- **Origin:** an artist is used only if Wikidata or MusicBrainz agrees with the Space Journey catalogue. Every item links to its evidence.
- **Citation:** the correct answer is what the supplied records say. A second program, which shares no code with the builder, must reach the same complete set.
- **Routes:** each stop was matched to a Wikidata place whose coordinates lie within 60 km of its city.

## How do I run it?

```
git clone https://github.com/spacelabdevteam-hub/cultural-grounding-benchmark
cd cultural-grounding-benchmark
pip install -r requirements.txt
python get_data.py
python run_local.py --model <model> --base-url <endpoint> --key-env <NAME_OF_KEY_VARIABLE>
```

`get_data.py` downloads the questions from Hugging Face and checks that they are the released files. `run_local.py` works with any OpenAI-compatible endpoint; `--cli codex` and `--cli claude` use the app you are signed in to, with every tool turned off. A full run uses about 480,000 input tokens and 15,000 output tokens.

To check the scoring itself, run `python tests/test_scoring.py`. It plays scripted models with known behaviour, such as one that always declines and one that cites everything, and confirms that each gets the score it deserves. The same checks run here on every change.

| Path | What it holds |
|---|---|
| `tasks/` | The three tests: exact prompts and scoring. Each file is also a Kaggle Benchmarks task |
| `run_local.py` | Runs the tests outside Kaggle |
| `tests/` | Checks of the data and the scoring |
| `build/` | How the questions were made. Needs the Space Journey source catalogue, which is not included |

### Lighteval adapter (optional)

Evaluate the same 380 frozen questions from Hugging Face using Lighteval 0.13.0, with the original CGB all-or-nothing grading functions, per-task error taxonomy and Wilson 95% half-width. See [the adapter guide](docs/lighteval.md) for setup, task names, the verified local Transformers runner, reproducibility checks and differences between runners. No API key or GPU is needed for the scripted software tests.

## Found a wrong answer?

[Report it here](https://github.com/spacelabdevteam-hub/cultural-grounding-benchmark/issues/new/choose) with the item number and a source we can check, in Spanish, English or Portuguese. You can also send the results of a model that is not in the table. [How corrections work](CONTRIBUTING.md).

## What are its limits?

- **No outside expert has reviewed the items yet.** Sources were cross-checked by program.
- **Space Journey wrote both the benchmark and the records.** The citation test measures fidelity to the records, not whether the records are true.
- **Gemini and Claude are not neutral here.** Gemini helped to curate the artist catalogue, and Claude helped to write the code and check the questions. Both are among the models measured.
- **Coverage is uneven.** Oceania has 15 of the 200 artists, and Portuguese has 8 of the 60 routes.
- **The answers are public.** Every row carries a canary string so that the files can be filtered out of training data.

The [full list of limits](https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark#limits) is on the dataset card.

## How do I cite it?

Use "Cite this repository" on this page, or:

> Duque Romero, D. A., & Space Journey. (2026). *Cultural Grounding Benchmark* (Version 0.1.0) [Data set]. https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark

Code: [MIT](LICENSE). Questions, answers and results: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Wikidata and MusicBrainz core data used here are CC0.

## En español

La tabla incluye las pruebas locales posteriores al piloto de 12 modelos. Qwen3 8B acertó 75 de 200 orígenes, 48 de 120 ejercicios con fuentes proporcionadas y 40 de 60 rutas. Las conclusiones siguientes corresponden al piloto original.

El Cultural Grounding Benchmark reúne 380 preguntas en español, inglés y portugués que miden si los modelos de IA saben de dónde son los artistas musicales, citan bien los registros que reciben y notan cuándo una parada patrimonial está en la ciudad equivocada. Lo hace [Space Journey](https://spacejourney.app) con sus registros abiertos de música, radio y viajes.

- **Lo que más separa a los modelos:** cuatro de doce nunca dieron por cierto un país equivocado; Gemma 4 31B lo hizo con el 30,5 % de los artistas (Gemma 4 26B A4B lo bajó al 23,0 %).
- **Citar un registro es fácil; citarlos todos, no:** entre el 93,3 % y el 100 % de aciertos con uno solo, y entre el 56,1 % y el 100 % con el conjunto completo.
- **¿Ves una respuesta equivocada?** [Avísanos aquí](https://github.com/spacelabdevteam-hub/cultural-grounding-benchmark/issues/new/choose) con el número de la pregunta y una fuente. Puedes escribir en español.

Es un piloto: ningún experto externo lo ha revisado todavía. Las preguntas y los resultados completos están en [Hugging Face](https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark).

## Em português

A tabela inclui avaliações locais posteriores ao piloto de 12 modelos. Qwen3 8B acertou 75 de 200 origens, 48 de 120 exercícios com fontes fornecidas e 40 de 60 rotas. As conclusões seguintes referem-se ao piloto original.

O Cultural Grounding Benchmark reúne 380 perguntas em espanhol, inglês e português que medem se os modelos de IA sabem de onde são os artistas musicais, citam bem os registros que recebem e percebem quando uma parada patrimonial está na cidade errada. É feito pela [Space Journey](https://spacejourney.app) com seus registros abertos de música, rádio e viagens.

- **O que mais separa os modelos:** quatro de doze nunca deram como certo um país errado; o Gemma 4 31B fez isso com 30,5% dos artistas (o Gemma 4 26B A4B reduziu para 23,0%).
- **Citar um registro é fácil; citar todos, não:** entre 93,3% e 100% de acertos com um só, e entre 56,1% e 100% com o conjunto completo.
- **Encontrou uma resposta errada?** [Avise aqui](https://github.com/spacelabdevteam-hub/cultural-grounding-benchmark/issues/new/choose) com o número da pergunta e uma fonte. Você pode escrever em português.

É um piloto: nenhum especialista externo o revisou ainda. As perguntas e os resultados completos estão no [Hugging Face](https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark).

---

## 🔗 Live Ecosystem & Mirrors

- **Live Leaderboard Space (Gradio 5 + MCP):** [spacejourney/cultural-grounding-leaderboard](https://huggingface.co/spaces/spacejourney/cultural-grounding-leaderboard)
- **Hugging Face Dataset & 14-Asset Collection:** [spacejourney/cultural-grounding-benchmark](https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark) · [14-Asset Collection](https://huggingface.co/collections/spacejourney/open-acoustic-telemetry-and-contemplative-ai-standards-6af1e2d1b0f697cba8c107c4)
- **Kaggle Dataset & 12-LLM EDA Notebook:** [Kaggle Dataset](https://www.kaggle.com/datasets/spacelabteam/cultural-grounding-benchmark) · [12-LLM Exploratory Notebook](https://www.kaggle.com/code/spacelabteam/cultural-grounding-benchmark-12-llm-eda)
- **Latest Release:** [v0.1.0](https://github.com/spacelabdevteam-hub/cultural-grounding-benchmark/releases/tag/v0.1.0)
