"""Retrain the full-article MiniLM on a CPU laptop.

The recipe matches src.next_stage_experiment.fit_encoder for minilm128:
seed 20261110, three epochs, AdamW at 2e-5, weight decay 0.01, gradient
clip 1, groups of 16 articles, 128-token chunks, mean-pooled features,
then a linear head. The frozen trainer itself stays on CUDA. This script
runs the same loop in float32 on CPU and writes
models/next_stage/final/minilm128, which is the folder deploy/hf-space
loads when HF_MODEL_REPO is set.

Train and test article text is not in Git. Restore it with
python -m src.next_stage_restore, which checks the published hashes.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ENCODER, ENCODER_REVISION, LABELS
from src.inference import SentimentNet, save_model
from src.next_stage import digest
from src.next_stage_protocol import primary_score
from src.serving import load_artifact
from src.tokenization import token_chunks
from src.tracking import tracking

SEED = 20261110
EPOCHS = 3
MAX_LENGTH = 128
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
CLIP = 1.0
ACCUMULATION = 16
CHUNK_BATCH = 4
TRAIN_CSV = ROOT / 'data/next_stage/pilot/development-v2/train.csv'
TRAIN_PROVENANCE = ROOT / 'reports/next_stage/train-provenance-v1.jsonl'
TEST_PROVENANCE = ROOT / 'reports/next_stage/final-test-v1/provenance.jsonl'
TEST_ANNOTATIONS = ROOT / 'reports/next_stage/final-test-v1/annotations.jsonl'
TEST_MANIFEST = ROOT / 'reports/next_stage/final-test-v1/test-manifest.json'
OUTPUT = ROOT / 'models/next_stage/final/minilm128'
CACHE = ROOT / 'data/next_stage/cpu-retrain'
DEFAULT_REPO = 'article-sentiment-minilm128'


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def published_test_rows():
    """The 691 frozen test articles: published provenance minus the recorded exclusions."""
    manifest = json.loads(TEST_MANIFEST.read_text(encoding='utf-8'))
    excluded = {row['id'] for row in manifest['exclusions']}
    excluded.update(manifest['source_quality_exclusions'])
    labels = {row['id']: row['second_pass']['label'] for row in read_jsonl(TEST_ANNOTATIONS)}
    selected = []
    for row in read_jsonl(TEST_PROVENANCE):
        if row['id'] in excluded:
            continue
        label = labels[row['id']]
        if label not in LABELS:
            raise ValueError('Test row has no resolved label: ' + row['id'])
        selected.append({**row, 'label': label})
    if len(selected) != manifest['article_rows']:
        raise ValueError('Rebuilt test membership does not match the frozen manifest')
    return selected


def fetch_articles(rows):
    """Download pinned Wikinews revisions and keep a row only when its text hash matches."""
    import httpx
    from src.article import extract_full_article
    from src.next_stage_collect import AGENT, API
    found = []
    with httpx.Client(timeout=30, headers={'User-Agent': AGENT}, follow_redirects=False) as client:
        api = API(client)
        for index, row in enumerate(rows, start=1):
            parsed = api.get(row['language'], action='parse', oldid=int(row['revision']),
                             prop='text|revid|externallinks|langlinks|categories')['parse']
            if str(parsed['revid']) != str(row['revision']):
                raise RuntimeError('Revision mismatch for ' + row['id'])
            text = extract_full_article(parsed['text'], row['title'])
            if digest(text) != row['text_sha256']:
                raise RuntimeError(
                    'Pinned revision renders differently now. The original bytes are only in the '
                    'ignored data/next_stage cache on the machine that built the study: ' + row['id'])
            found.append({'id': row['id'], 'language': row['language'], 'label': row['label'], 'text': text})
            print(f'Fetched {index}/{len(rows)} {row["id"]}', flush=True)
    return pd.DataFrame(found)


def load_train(limit):
    if TRAIN_CSV.is_file():
        frame = pd.read_csv(TRAIN_CSV)
        if limit:
            frame = frame.iloc[:limit].copy()
        return frame
    if not limit:
        print(
            'Train articles are not in Git. From the repository root, with the virtual environment active, run:\n'
            '  python -m src.next_stage_restore\n'
            'That downloads the pinned Wikinews revisions and checks the published hashes. '
            'If a hash fails, MediaWiki rendered the page differently, and the original files '
            'exist only on the machine that created data/next_stage (not in this clone).',
            file=sys.stderr)
        raise SystemExit(2)
    provenance = read_jsonl(TRAIN_PROVENANCE)[:limit]
    print(f'train.csv is absent; fetching {len(provenance)} pinned train articles for this limited run.', flush=True)
    return fetch_articles(provenance)


def load_test():
    cached = CACHE / 'test.csv'
    if cached.is_file():
        return pd.read_csv(cached)
    frame = fetch_articles(published_test_rows())
    cached.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cached, index=False)
    return frame


def article_logits(net, tokenizer, text):
    chunks = token_chunks(text, tokenizer, MAX_LENGTH)
    features = []
    for start in range(0, len(chunks), CHUNK_BATCH):
        tokens = tokenizer.pad(chunks[start:start + CHUNK_BATCH], padding=True, return_tensors='pt')
        features.append(net.features(tokens))
    return net.head(torch.cat(features).mean(0))


def checkpoint_path(output):
    return output.parent.parent / 'cpu-retrain' / (output.name + '.pt')


def fit(frame, output, epochs):
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION)
    net = SentimentNet(AutoModel.from_pretrained(ENCODER, revision=ENCODER_REVISION))
    net.train()
    labels = torch.tensor([LABELS.index(value) for value in frame.label])
    counts = torch.bincount(labels, minlength=3).float()
    class_weights = len(frame) / (3 * counts)
    steps = epochs * math.ceil(len(frame) / ACCUMULATION)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), max(steps, 1))
    state = checkpoint_path(output)
    start_epoch = 0
    if state.is_file():
        saved = torch.load(state, map_location='cpu', weights_only=False)
        net.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        start_epoch = saved['epoch']
        print(f'Resuming after epoch {start_epoch}', flush=True)
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        net.train()
        order = np.random.default_rng(SEED + epoch).permutation(len(frame))
        total = 0.0
        for start in range(0, len(order), ACCUMULATION):
            group = order[start:start + ACCUMULATION]
            optimizer.zero_grad(set_to_none=True)
            for index in group:
                logits = article_logits(net, tokenizer, frame.iloc[int(index)].text)
                target = labels[int(index):int(index) + 1]
                loss = torch.nn.functional.cross_entropy(logits[None], target) * class_weights[labels[int(index)]]
                (loss / len(group)).backward()
                total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            optimizer.step()
            schedule.step()
        state.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'epoch': epoch + 1, 'model': net.state_dict(),
                    'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict()}, state)
        print(f'Epoch {epoch + 1}/{epochs} mean loss {total / len(frame):.4f}', flush=True)
    elapsed = time.perf_counter() - started
    meta = {
        'kind': 'article_encoder',
        'model_version': 'article-minilm-128-ft-v1',
        'precision': 'fp32',
        'max_length': MAX_LENGTH,
        'article_feature_pooling': 'mean',
        'input_policy': 'full-article-v5',
        'encoder': ENCODER,
        'encoder_revision': ENCODER_REVISION,
        'license': 'Apache-2.0',
        'label_status': 'AI-labelled · Codex-reviewed',
        'human_gold': False,
        'fit_rows': int(len(frame)),
        'initialization': 'CPU retrain of the pinned base encoder. Not the original CUDA bf16 checkpoint.',
        'aggregation': 'Equal mean chunk features before linear article head',
        'training': {
            'seed': SEED, 'epochs': epochs, 'accumulation': ACCUMULATION,
            'learning_rate': LEARNING_RATE, 'device': 'cpu', 'seconds': elapsed,
        },
    }
    save_model(output, net.eval(), tokenizer, meta)
    print(f'Saved {output} in {elapsed:.1f}s', flush=True)
    return elapsed


def score(frame, model_path):
    predictor = load_artifact(model_path)
    predicted = []
    for row in frame.itertuples(index=False):
        scores = predictor.predict_proba([row.text])[0]
        predicted.append(LABELS[int(np.argmax(scores))])
    per_language = {}
    for language in ('de', 'en', 'ja'):
        mask = frame.language == language
        if int(mask.sum()) == 0:
            continue
        per_language[language] = float(f1_score(
            frame.label[mask], np.array(predicted)[mask], labels=LABELS, average='macro', zero_division=0))
        print(f'{language} macro-F1 {per_language[language]:.4f} on {int(mask.sum())} articles', flush=True)
    if 'de' in per_language and 'en' in per_language:
        value = primary_score(per_language)
        print(f'DE/EN macro-F1 {value:.4f}. The original CUDA MiniLM score on this test was 0.5928.', flush=True)
        return value
    return None


def upload(path, repo):
    command = ['hf', 'upload', repo, str(path), '.']
    print(' '.join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=0, help='Use only the first N train articles. For a smoke run.')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--no-evaluate', action='store_true')
    parser.add_argument('--upload', action='store_true')
    parser.add_argument('--repo', default=os.environ.get('HF_MODEL_REPO', ''))
    args = parser.parse_args()
    frame = load_train(args.limit)
    if (args.output / 'artifact.json').is_file() and not args.limit:
        print(f'{args.output} already has an artifact. Delete it to train again.', flush=True)
    else:
        import mlflow
        tracking()
        with mlflow.start_run(run_name='CPU MiniLM retrain'):
            mlflow.set_tags({'phase': 'cpu-minilm-retrain', 'device': 'cpu', 'human_gold': 'false'})
            mlflow.log_params({'fit_rows': len(frame), 'epochs': args.epochs, 'max_length': MAX_LENGTH,
                               'accumulation': ACCUMULATION, 'seed': SEED})
            elapsed = fit(frame, args.output, args.epochs)
            mlflow.log_metric('training_seconds', elapsed)
            per_article = elapsed / max(len(frame) * args.epochs, 1)
            print(f'{per_article:.2f}s per article-epoch on this machine.', flush=True)
            print(f'A full run of 240 articles and 3 epochs would be about {per_article * 240 * 3 / 3600:.2f} hours at this speed.', flush=True)
    if not args.no_evaluate and not args.limit:
        value = score(load_test(), args.output)
        if value is not None:
            try:
                import mlflow
                mlflow.log_metric('de_en_macro_f1', value)
            except Exception:
                pass
    if args.upload:
        repo = args.repo
        if not repo or '/' not in repo:
            raise SystemExit('Pass --repo your-user/article-sentiment-minilm128 or set HF_MODEL_REPO.')
        upload(args.output, repo)


if __name__ == '__main__':
    main()
