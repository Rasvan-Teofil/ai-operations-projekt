"""Download serving weights, then replace this process with uvicorn.

The fine-tuned MiniLM is used when HF_MODEL_REPO is set. Otherwise the pinned
base encoder is downloaded into models/minilm_base, which the API already
labels as a prototype fallback. Nothing here is committed.
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_REPO = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
BASE_REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
BASE_FILES = (
    'config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
    'special_tokens_map.json', 'sentencepiece.bpe.model',
)
REPO_NAME = re.compile(r'[A-Za-z0-9._-]+/[A-Za-z0-9._-]+')


def planned_downloads(env, root):
    repo = env.get('HF_MODEL_REPO', '').strip()
    if repo:
        if not REPO_NAME.fullmatch(repo):
            raise ValueError('HF_MODEL_REPO must look like owner/name')
        revision = env.get('HF_MODEL_REVISION', '').strip() or None
        return [{
            'repo': repo,
            'revision': revision,
            'dest': Path(root) / 'models' / 'next_stage' / 'final' / 'minilm128',
            'allow_patterns': None,
        }]
    dest = Path(root) / 'models' / 'minilm_base'
    if (dest / 'config.json').is_file() and (dest / 'model.safetensors').is_file():
        return []
    return [{
        'repo': BASE_REPO,
        'revision': BASE_REVISION,
        'dest': dest,
        'allow_patterns': list(BASE_FILES),
    }]


def fetch(plans, token):
    from huggingface_hub import snapshot_download
    for plan in plans:
        plan['dest'].mkdir(parents=True, exist_ok=True)
        snapshot_download(
            plan['repo'],
            revision=plan['revision'],
            local_dir=str(plan['dest']),
            token=token or None,
            allow_patterns=plan['allow_patterns'],
        )


def main():
    token = os.environ.get('HF_TOKEN', '').strip()
    plans = planned_downloads(os.environ, ROOT)
    if plans and os.environ.get('HF_HUB_OFFLINE') == '1':
        raise SystemExit('Weights are missing and HF_HUB_OFFLINE=1, so nothing can be downloaded')
    if plans:
        fetch(plans, token)
    port = os.environ.get('PORT', '7860')
    os.execvp('python', [
        'python', '-m', 'uvicorn', 'app.main:app',
        '--host', '0.0.0.0', '--port', port, '--workers', '1',
    ])


if __name__ == '__main__':
    main()
