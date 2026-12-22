# How to help

You can write in Spanish, English or Portuguese. / Puedes escribir en español. / Você pode escrever em português.

## Correct an answer

[Open a "Wrong answer" report](https://github.com/spacelabdevteam-hub/cultural-grounding-benchmark/issues/new/choose) with the item number (for example `origin-012`) and a source that does not come from Space Journey: an official site, a library or archive, the press, Wikidata or MusicBrainz.

1. We check the source in the open, in the same report.
2. If the answer is wrong or can be defended both ways, the item is corrected or removed in the next version.
3. Scores always name the version they were measured on, so earlier results are not rewritten.

People who know a scene, a language or a city first-hand are especially welcome. Knowing that an artist is claimed by two countries is exactly what our program cannot see.

## Add a model

Run `run_local.py` with tools, browsing and retrieval turned off, then open a "Model results" report and attach the three `*_breakdown.json` files from `results/<model>/`. Results sent by others are marked as such in the table.

## Change the code

Pull requests are welcome. `tasks/*.py` are written by `build/04_write_tasks.py`, so change the generator and the tasks together. `python tests/test_scoring.py` must end with `0 failures`.

The questions live on [Hugging Face](https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark), not here. Please report a wrong item instead of sending a changed file.
