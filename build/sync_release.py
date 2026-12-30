"""Sync one verified HF evaluation to the pilot table. Run with Python 3.11+."""
import argparse
import datetime
import json
import math
from pathlib import Path
import re
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
HUB = 'https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark'
TASKS = {'living_music_origin': 200, 'cultural_source_citation': 120, 'heritage_route_integrity': 60}


def score(d, task, model):
    n = TASKS[task]
    items = d['items']
    if (d['task'] != task or d['run']['model'] != model or d['version'] != '0.1.0'
            or d['run']['access'] != 'Ollama local' or d['n'] != n or len(items) != n
            or len({i['item_id'] for i in items}) != n
            or any(i['correct'] not in (0, 1) for i in items)):
        raise ValueError(task)
    p = sum(i['correct'] for i in items) / n
    if round(p, 4) != d['score']:
        raise ValueError('Score mismatch')
    z = 1.96
    mid = p + z*z/(2*n)
    span = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    lo, hi = [(mid + sign*span)/(1+z*z/n) for sign in (-1, 1)]
    return f'{p:.1%} ({lo:.0%}–{hi:.0%})'


def sync(name, sha, day):
    if not re.fullmatch('[a-f0-9]{40}', sha) or not re.fullmatch('[a-z0-9.]+:[0-9]+b|errors', name):
        raise ValueError('Invalid release')
    slug = name.replace(':', '-')
    def read(path):
        with urlopen(f'{HUB}/resolve/{sha}/{path}', timeout=30) as r:
            return r.read().decode()
    card = read('README.md')
    if f'<!-- local-eval-{slug} -->' not in card:
        raise ValueError('Missing release marker')
    doc, log = ROOT/'README.md', ROOT/'CHANGELOG.md'
    text, history = doc.read_text(encoding='utf8'), log.read_text(encoding='utf8')
    link = f'{HUB}/commit/{sha}'
    if link in history:
        print('Already synchronized')
        return
    if name == 'errors':
        title = 'Qwen3 error analysis'
        if '### Qwen3 · Error analysis' not in card:
            raise ValueError('No error analysis')
        text = text.replace('## How were the correct answers established?', f'[Qwen3 error counts by task]({HUB}/blob/{sha}/README.md)\n\n## How were the correct answers established?')
    else:
        title = name + ' · 380 local evaluations'
        path = f'results/{slug}'
        cells = [score(json.loads(read(f'{path}/{t}_breakdown.json')), t, name) for t in TASKS]
        anchor = '\n\n**Where each model was measured.**'
        if text.count(anchor) != 1 or f'[{name}](' in text:
            raise ValueError('Check table manually')
        row = f'| [{name}]({HUB}/tree/{sha}/{path}) | ' + ' | '.join(cells) + ' | Ollama local | off |'
        text = text.replace(anchor, '\n'+row+anchor)
    if history.count('## [0.1.0]') != 1:
        raise ValueError('Unexpected changelog')
    pos = history.index('## ')
    history = history[:pos] + f'## {day} · {title}\n\n[Verified Hugging Face release]({link}) · Question set unchanged (v0.1.0).\n\n' + history[pos:]
    doc.write_text(text, encoding='utf8', newline='\n')
    log.write_text(history, encoding='utf8', newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('sha')
    parser.add_argument('day', type=datetime.date.fromisoformat)
    args = parser.parse_args()
    sync(args.name, args.sha, args.day)
