import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.cpu_minilm_retrain import ACCUMULATION, EPOCHS, MAX_LENGTH, SEED, published_test_rows


def test_recipe_matches_the_recorded_minilm_fit():
    assert SEED == 20261110
    assert EPOCHS == 3
    assert MAX_LENGTH == 128
    assert ACCUMULATION == 16


def test_published_test_membership_is_the_691_article_set():
    rows = published_test_rows()
    manifest = json.loads((ROOT / 'reports/next_stage/final-test-v1/test-manifest.json').read_text())
    assert len(rows) == 691 == manifest['article_rows']
    counts = {}
    for row in rows:
        key = row['language'] + ':' + row['label']
        counts[key] = counts.get(key, 0) + 1
    assert counts == manifest['language_label_counts']


def test_full_run_stops_when_the_train_file_is_missing():
    if (ROOT / 'data/next_stage/pilot/development-v2/train.csv').is_file():
        return
    completed = subprocess.run(
        [sys.executable, 'scripts/cpu_minilm_retrain.py'],
        cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 2
    assert 'next_stage_restore' in completed.stderr + completed.stdout
