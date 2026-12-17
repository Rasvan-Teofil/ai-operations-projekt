"""Last-resort CPU classifier: pinned MiniLM base encoder, no trained head.

Used only when the fine-tuned article artifact and the serving-selection file
are both absent, and models/minilm_base holds the local encoder files.
Class prototypes are not the evaluated fine-tune. The API does not download them.
"""
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.config import ENCODER_REVISION, LABELS
from src.tokenization import token_chunks

CHUNK_LENGTH = 128
TEMPERATURE = 0.15
PROTOTYPES = {
    'negative': 'The article reports losses, damage, layoffs, injury, decline, or a harmful outcome.',
    'neutral': 'The article reports a schedule, a fact, or a procedure without praising or criticising the outcome.',
    'positive': 'The article reports gains, record earnings, recovery, success, or a beneficial outcome.',
}


def encoder_present(path):
    path = Path(path)
    return (path / 'config.json').is_file() and (path / 'model.safetensors').is_file()


def probabilities_from_similarity(similarities):
    scaled = [value / TEMPERATURE for value in similarities]
    peak = max(scaled)
    weights = [math.exp(value - peak) for value in scaled]
    total = sum(weights)
    return [weight / total for weight in weights]


class PrototypeSentimentPredictor:
    version = 'minilm-base-prototype-' + ENCODER_REVISION[:12]
    display_name = 'MiniLM base encoder with class prototypes (fine-tuned head not installed)'
    role = 'prototype_stand_in'
    meta = {
        'kind': 'minilm_prototype',
        'score_method': 'Cosine similarity to three class prototypes, then softmax; uncalibrated; not the frozen-test fine-tune',
        'max_length': CHUNK_LENGTH,
        'encoder_revision': ENCODER_REVISION,
    }

    def __init__(self, path):
        path = Path(path)
        if not encoder_present(path):
            raise FileNotFoundError('MiniLM base encoder is not installed')
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(path, local_files_only=True)
        self.encoder.to('cpu').eval()
        self.prototypes = torch.stack([self._embed(PROTOTYPES[label]) for label in LABELS])

    def _embed(self, text):
        chunks = token_chunks(text, self.tokenizer, CHUNK_LENGTH)
        pieces = []
        for start in range(0, len(chunks), 16):
            tokens = self.tokenizer.pad(chunks[start:start + 16], padding=True, return_tensors='pt')
            hidden = self.encoder(**tokens).last_hidden_state
            mask = tokens['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            pieces.append((hidden * mask).sum(1) / mask.sum(1).clamp(min=1))
        pooled = torch.cat(pieces).mean(0)
        return torch.nn.functional.normalize(pooled, dim=0)

    @torch.inference_mode()
    def predict_proba(self, texts):
        rows = []
        for text in texts:
            vector = self._embed(text)
            similarity = (self.prototypes @ vector).tolist()
            rows.append(probabilities_from_similarity(similarity))
        return np.asarray(rows, dtype=np.float64)
