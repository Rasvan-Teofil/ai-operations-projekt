import json
import logging
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.language_guess import guess_language
from app.schemas import PredictRequest, Scores, Prediction, Highlight, Analysis
from src.config import LABELS, MODELS
from src.fetch import FetchError, article_text
from src.article import ARTICLE_POLICY, ArticleError

ModelID = Literal['qwen3_4b', 'minilm_v2', 'linearsvc_v2', 'frozen_news_v3',
                  'minilm_fp32_news_v3', 'minilm_bf16_news_v3', 'linearsvc_news_v3',
                  'frozen_news_v4', 'minilm_fp32_news_v4', 'minilm_bf16_news_v4', 'linearsvc_news_v4',
                  'qwen_news_v5', 'qwen_fewshot_v5', 'qwen_lora_v5',
                  'article_frozen_v1', 'article_minilm_v1', 'article_qwen_zero_v1', 'article_qwen_lora_v1', 'article_qwen_lora_optimizer_v1']
ARTICLE_MODELS = {'article_frozen_v1': 'frozen128', 'article_minilm_v1': 'minilm128',
                  'article_qwen_zero_v1': 'qwen-zero', 'article_qwen_lora_v1': 'qwen-lora'}
EXPLORATORY_MODELS = {'article_qwen_lora_optimizer_v1': 'optimizer_candidate/v1/profile'}
MODEL_NAMES = {'qwen3_4b': 'Qwen3 4B · financial rubric · historical zero-shot',
               'minilm_v2': 'MiniLM · fine-tuned BF16 · legacy financial data',
               'linearsvc_v2': 'TF-IDF + LinearSVC · legacy financial data',
               'frozen_news_v3': 'Frozen MiniLM · AI news pilot',
               'minilm_fp32_news_v3': 'MiniLM v1 recipe · AI news pilot',
               'minilm_bf16_news_v3': 'MiniLM v2 recipe · AI news pilot',
               'linearsvc_news_v3': 'LinearSVC · AI news pilot',
               'frozen_news_v4': 'Frozen MiniLM · expanded AI news',
               'minilm_fp32_news_v4': 'MiniLM FP32 · expanded AI news',
               'minilm_bf16_news_v4': 'MiniLM BF16 · expanded AI news',
               'linearsvc_news_v4': 'LinearSVC · expanded AI news',
               'qwen_news_v5': 'Qwen · matched news rubric',
               'qwen_fewshot_v5': 'Qwen · six Train examples',
               'qwen_lora_v5': 'Qwen · own LoRA fine-tuning',
               'article_frozen_v1': 'Full article · frozen MiniLM + trained head',
               'article_minilm_v1': 'Full article · own MiniLM fine-tuning',
               'article_qwen_zero_v1': 'Full article · Qwen news rubric',
               'article_qwen_lora_v1': 'Full article · own Qwen LoRA',
               'article_qwen_lora_optimizer_v1': 'Full article · optimizer candidate · quality not independently evaluated'}
CPU_DEMO_ID = 'article_minilm_v1'
RESEARCH_SELECTED_ID = 'article_qwen_lora_v1'
PUBLISHED_PRIMARY = {
    CPU_DEMO_ID: {
        'name': 'Full article · own MiniLM fine-tuning',
        'role': 'cpu_demo',
        'de_en_macro_f1': 0.5928,
    },
    RESEARCH_SELECTED_ID: {
        'name': 'Full article · own Qwen LoRA',
        'role': 'research_selected',
        'de_en_macro_f1': 0.8218,
    },
}
MODEL_NOTES = {
    'cpu_demo': 'CPU demo: fine-tuned multilingual MiniLM. Lighter than the research-selected Qwen LoRA on the frozen DE/EN test (0.5928 vs 0.8218 macro-F1). Scores are uncalibrated.',
    'research_selected': 'Research-selected Qwen3-4B LoRA. DE/EN macro-F1 0.8218 on the frozen test. It needs the local GPU weights. The CPU demo MiniLM scored 0.5928 on the same test.',
    'prototype_stand_in': 'This process is using the pinned MiniLM base encoder with class prototypes because the fine-tuned article head is not installed. It is not the evaluated MiniLM (0.5928) or the selected Qwen LoRA (0.8218).',
    'serving_selection': 'Loaded from the local serving selection. The CPU demo MiniLM is used when models/next_stage/final/minilm128 is present. Qwen LoRA (0.8218) remains selectable. MiniLM’s frozen-test score is 0.5928.',
    'requested': 'Requested model. The CPU demo default is the full-article MiniLM fine-tune (0.5928 DE/EN macro-F1). The research-selected model is Qwen LoRA (0.8218).',
}


def describe_model(predictor, requested, default_id):
    active = requested or default_id
    role = getattr(predictor, 'role', None) if predictor is not None else None
    if role != 'prototype_stand_in':
        if active == CPU_DEMO_ID:
            role = 'cpu_demo'
        elif active == RESEARCH_SELECTED_ID:
            role = 'research_selected'
        elif requested:
            role = 'requested'
        elif predictor is not None:
            role = 'serving_selection'
        else:
            role = None
    name = MODEL_NAMES.get(active) if active in MODEL_NAMES else None
    if name is None and predictor is not None:
        name = getattr(predictor, 'display_name', None)
    return active, name, role


def serving_selection_allowed(model):
    return model in ('frozen', 'finetuned', 'centroid', 'majority', 'development/release',
                     'local_llm', 'local_llm_reference',
                     *(str(Path('next_stage/final') / folder) for folder in ARTICLE_MODELS.values()))


def candidate_paths():
    return {'qwen3_4b': MODELS / 'local_llm', 'minilm_v2': MODELS / 'development/release',
            'linearsvc_v2': MODELS / 'local_llm_reference',
            **{name: MODELS / 'common_data_v3' / name for name in
               ['frozen_news_v3', 'minilm_fp32_news_v3', 'minilm_bf16_news_v3', 'linearsvc_news_v3']},
            **{name: MODELS / 'expanded_news_v4/final' / name for name in
               ['frozen_news_v4', 'minilm_fp32_news_v4', 'minilm_bf16_news_v4', 'linearsvc_news_v4']},
            **{name: MODELS / 'llm_adaptation_v5/final' / name for name in
               ['qwen_news_v5', 'qwen_fewshot_v5', 'qwen_lora_v5']},
            **{name: MODELS / 'next_stage/final' / folder for name, folder in ARTICLE_MODELS.items()},
            **{name: MODELS / folder for name, folder in EXPLORATORY_MODELS.items()}}


def load_named_predictor(name):
    from src.serving import load_artifact
    return load_artifact(candidate_paths()[name])


def load_from_serving_selection():
    from src.serving import load_artifact
    selection_file = MODELS / 'serving_selected.json'
    if not selection_file.exists():
        selection_file = MODELS / 'selected.json'
    selection = json.loads(selection_file.read_text())
    if not serving_selection_allowed(selection['model']):
        raise ValueError('Unknown selected model')
    predictor = load_artifact(MODELS / selection['model'])
    if predictor.version != selection['model_version']:
        raise ValueError('Selected version differs from the local artifact')
    return predictor


def load_predictor():
    import torch
    torch.set_num_threads(4)  # Same CPU thread bound as the measured comparison.
    override = os.getenv('SENTIMENT_ARTIFACT')
    if override:
        from src.serving import load_artifact
        return load_artifact(Path(override))
    requested = os.getenv('SENTIMENT_MODEL', '').strip()
    if requested in ('serving', 'serving_selected'):
        return load_from_serving_selection()
    if requested:
        if requested not in candidate_paths():
            raise ValueError('Unknown SENTIMENT_MODEL')
        return load_named_predictor(requested)
    # CPU demo when the evaluated MiniLM artifact is on disk. Otherwise keep an
    # existing serving file so a GPU checkout does not change until MiniLM is present.
    if (candidate_paths()[CPU_DEMO_ID] / 'artifact.json').is_file():
        return load_named_predictor(CPU_DEMO_ID)
    if (MODELS / 'serving_selected.json').exists() or (MODELS / 'selected.json').exists():
        return load_from_serving_selection()
    from app.prototype_sentiment import encoder_present, PrototypeSentimentPredictor
    base = MODELS / 'minilm_base'
    if encoder_present(base):
        return PrototypeSentimentPredictor(base)
    raise FileNotFoundError('Local model artifact unavailable')



def create_app(queue_timeout=None):
    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.predictor = load_predictor()
        except Exception:
            logging.getLogger(__name__).exception('Local artifact could not be loaded')
            app.state.predictor = None
        app.state.default_id = None
        for name, path in candidate_paths().items():
            try:
                if app.state.predictor and json.loads((path / 'artifact.json').read_text())['model_version'] == app.state.predictor.version:
                    app.state.predictors[name] = app.state.predictor
                    app.state.default_id = name
            except (OSError, ValueError, KeyError):
                pass
        yield
    app = FastAPI(title='Article sentiment', lifespan=lifespan)
    # Empty by default so local uvicorn behaviour stays the same. Set this on the
    # Space when a browser on another origin (the Vercel site) calls it directly.
    cors_origins = [item.strip() for item in os.getenv('SENTIMENT_CORS_ORIGINS', '').split(',') if item.strip()]
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=['GET', 'POST', 'OPTIONS'],
            allow_headers=['Content-Type', 'Accept'],
            allow_credentials=False,
        )
    app.state.predictor = None
    app.state.predictors = {}
    app.state.default_id = None
    static = Path(__file__).resolve().parent / 'static'
    app.mount('/static', StaticFiles(directory=static), name='static')
    licensing = Path(__file__).resolve().parents[1] / 'licenses'
    app.mount('/licenses/notices', StaticFiles(directory=licensing / 'notices'), name='license-notices')
    inference_lock = threading.BoundedSemaphore(1)
    wait_limit = float(os.getenv('SENTIMENT_QUEUE_TIMEOUT', '2.0')) if queue_timeout is None else queue_timeout
    if wait_limit < 0:
        raise ValueError('Queue timeout must be nonnegative')

    @app.get('/health')
    def health(model: ModelID | None = None):
        p = app.state.predictor if model is None else app.state.predictors.get(model)
        available = p is not None or (model is not None and (candidate_paths()[model] / 'artifact.json').exists())
        active, name, role = describe_model(p, model, app.state.default_id)
        return {'status': 'ok' if p else 'not_loaded' if available else 'unavailable', 'model_loaded': p is not None,
                'model_available': available, 'model_id': active,
                'model_name': name, 'model_role': role,
                'model_note': MODEL_NOTES.get(role) if role else None,
                'model_version': p.version if p else None,
                'model_kind': getattr(p, 'meta', {}).get('kind') if p else None,
                'score_method': getattr(p, 'meta', {}).get('score_method', 'Normalized model scores; uncalibrated') if p else None,
                'cpu_demo_model': CPU_DEMO_ID, 'research_selected_model': RESEARCH_SELECTED_ID}

    @app.get('/models')
    def models():
        records = []
        for name, path in candidate_paths().items():
            try:
                meta = json.loads((path / 'artifact.json').read_text())
                version, available = meta['model_version'], True
            except (OSError, ValueError, KeyError):
                meta, version, available = {}, None, False
            if meta.get('article_overflow') == 'reject':
                context = f"Complete article up to {meta['max_article_tokens']} article tokens; overflow rejected, no truncation."
            elif meta.get('kind') == 'local_llm':
                context = f"Up to {meta.get('max_article_tokens', 'unknown')} article tokens; beginning/end retained above limit; middle omitted."
            elif meta.get('max_length'):
                context = f"{meta['max_length']}-token chunks; {meta.get('aggregation', 'uniform')} aggregation."
            else:
                context = 'See the recorded artifact policy.'
            records.append({'id': name, 'name': MODEL_NAMES[name], 'model_version': version,
                            'available': available, 'loaded': name in app.state.predictors,
                            'input_policy': ARTICLE_POLICY, 'context_policy': context,
                            'evaluated_scope': ('Exploratory candidate trained on all 240 Train articles after optimizer ablation. Synthetic DE/EN/JA smoke checks only; no independent quality score or new final-Test evaluation.'
                                                if name in EXPLORATORY_MODELS else 'Native DE/EN/JA full Wikinews articles; project-reviewed reference labels, confirmed 14 November 2026; original annotation provenance retained; uncalibrated scores.'
                                                if name in ARTICLE_MODELS else 'Historical short texts/headlines/leads; full-article and Japanese quality not established.'),
                            'comparison_group': 'optimizer-candidate-v1' if name in EXPLORATORY_MODELS else 'full-article-v1' if name in ARTICLE_MODELS else 'historical',
                            'is_default': name == app.state.default_id,
                            'experimental': name in EXPLORATORY_MODELS or name in ARTICLE_MODELS or name.endswith(('_news_v3', '_news_v4')) or name in
                                ('qwen_news_v5', 'qwen_fewshot_v5', 'qwen_lora_v5')})
        return {'default': app.state.default_id, 'models': records,
                'article_research_choice': RESEARCH_SELECTED_ID, 'article_fast_alternative': CPU_DEMO_ID,
                'cpu_demo_default': CPU_DEMO_ID,
                'published_primary_scores': PUBLISHED_PRIMARY,
                'v5_research_choice': 'qwen_lora_v5', 'v5_fast_alternative': 'minilm_bf16_news_v4'}

    @app.get('/', include_in_schema=False)
    @app.get('/demo', include_in_schema=False)
    def demo():
        return FileResponse(static / 'index.html')

    @app.get('/licenses', include_in_schema=False)
    def licenses_page():
        return FileResponse(static / 'licenses.html')

    @app.get('/licenses/inventory')
    def license_inventory():
        # Same reviewed inventory as Git; no network or model load for this route.
        return json.loads((licensing / 'inventory.json').read_text(encoding='utf-8'))

    @app.get('/project/{document}', include_in_schema=False)
    def project_document(document: str):
        root = Path(__file__).resolve().parents[1]
        documents = {'readme': 'README.md', 'next-stage': 'docs/next-stage.md',
                     'archive': 'docs/archive/project-history-through-v5.md',
                     'protocol': 'reports/next_stage/protocol.json',
                     'progress': 'reports/next_stage/progress.json',
                     'final-report': 'reports/next_stage/comparison-v1.md',
                     'model-cards': 'reports/next_stage/model-cards-v1.md',
                     'reproduction': 'docs/reproduce-full-article.md',
                     'structure': 'docs/repository-structure.md',
                     'japanese': 'docs/languages/japanese.md',
                     'overview': 'docs/project-overview.md',
                     'data-sources': 'docs/data/README.md',
                     'data-review': 'reports/data-review/project-review-v1.json'}
        if document not in documents:
            raise HTTPException(404, 'Unknown project document')
        path = root / documents[document]
        if not path.is_file():
            raise HTTPException(503, 'Project document unavailable')
        return FileResponse(path, media_type='application/json' if document in ('protocol', 'progress', 'data-review') else 'text/plain; charset=utf-8')

    @app.get('/comparison/full-article-development', include_in_schema=False)
    def full_article_development():
        path = Path(__file__).resolve().parents[1] / 'reports/next_stage/development-v1.json'
        if not path.exists():
            raise HTTPException(503, 'Full-article development has not completed')
        return json.loads(path.read_text())

    @app.get('/comparison/full-article-development.svg', include_in_schema=False)
    def full_article_development_chart():
        path = Path(__file__).resolve().parents[1] / 'reports/next_stage/development-summary.svg'
        if not path.exists():
            raise HTTPException(503, 'Full-article development chart unavailable')
        return FileResponse(path, media_type='image/svg+xml')

    @app.get('/comparison/full-article', include_in_schema=False)
    def full_article_comparison():
        from src.config import REPORTS
        path = REPORTS / 'next_stage/comparison-v1.json'
        if not path.exists():
            raise HTTPException(503, 'Full-article final comparison has not completed')
        return json.loads(path.read_text())

    @app.get('/comparison/full-article.svg', include_in_schema=False)
    def full_article_comparison_chart():
        from src.config import REPORTS
        path = REPORTS / 'data-review/comparison-reviewed-v1.svg'
        if not path.exists():
            raise HTTPException(503, 'Full-article final comparison chart unavailable')
        return FileResponse(path, media_type='image/svg+xml')

    @app.get('/comparison', include_in_schema=False)
    def comparison():
        from src.config import REPORTS
        path = REPORTS / 'local_llm/comparison.json'
        if not path.exists():
            raise HTTPException(503, 'Comparison has not been completed')
        return json.loads(path.read_text())

    @app.get('/comparison.svg', include_in_schema=False)
    def comparison_chart():
        from src.config import REPORTS
        path = REPORTS / 'local_llm/comparison.svg'
        if not path.exists():
            raise HTTPException(503, 'Comparison has not been completed')
        return FileResponse(path, media_type='image/svg+xml')

    @app.get('/comparison/news-v3', include_in_schema=False)
    def news_comparison():
        from src.config import REPORTS
        path = REPORTS / 'common_data_v3/comparison.json'
        if not path.exists():
            raise HTTPException(503, 'News pilot results unavailable')
        return json.loads(path.read_text())

    @app.get('/comparison/news-v3.svg', include_in_schema=False)
    def news_comparison_chart():
        from src.config import REPORTS
        path = REPORTS / 'common_data_v3/comparison.svg'
        if not path.exists():
            raise HTTPException(503, 'News pilot results unavailable')
        return FileResponse(path, media_type='image/svg+xml')

    @app.get('/comparison/news-v4', include_in_schema=False)
    def expanded_comparison():
        from src.config import REPORTS
        path = REPORTS / 'expanded_news_v4/comparison.json'
        if not path.exists():
            raise HTTPException(503, 'Expanded news comparison has not been completed')
        return json.loads(path.read_text())

    @app.get('/comparison/news-v4.svg', include_in_schema=False)
    def expanded_chart():
        from src.config import REPORTS
        path = REPORTS / 'expanded_news_v4/comparison.svg'
        if not path.exists():
            raise HTTPException(503, 'Expanded news comparison has not been completed')
        return FileResponse(path, media_type='image/svg+xml')

    @app.get('/comparison/news-v4-learning.svg', include_in_schema=False)
    def expanded_learning_chart():
        from src.config import REPORTS
        path = REPORTS / 'expanded_news_v4/learning_curve.svg'
        if not path.exists():
            raise HTTPException(503, 'Training-only learning curve has not been completed')
        return FileResponse(path, media_type='image/svg+xml')

    @app.get('/comparison/news-v5', include_in_schema=False)
    def llm_adaptation_comparison():
        from src.config import REPORTS
        path = REPORTS / 'llm_adaptation_v5/comparison.json'
        if not path.exists():
            raise HTTPException(503, 'Matched-task LLM comparison has not been completed')
        return json.loads(path.read_text())

    @app.get('/comparison/news-v5.svg', include_in_schema=False)
    def llm_adaptation_chart():
        from src.config import REPORTS
        path = REPORTS / 'llm_adaptation_v5/comparison.svg'
        if not path.exists():
            raise HTTPException(503, 'Matched-task LLM comparison has not been completed')
        return FileResponse(path, media_type='image/svg+xml')

    @app.get('/comparison/news-v5-development.svg', include_in_schema=False)
    def llm_adaptation_development_chart():
        from src.config import REPORTS
        path = REPORTS / 'llm_adaptation_v5/development.svg'
        if not path.exists():
            raise HTTPException(503, 'Train-only LLM development comparison has not been completed')
        return FileResponse(path, media_type='image/svg+xml')

    def input_text(payload):
        try:
            if payload.text is not None:
                text = payload.text
            else:
                text = article_text(payload.url, policy=ARTICLE_POLICY)
        except FetchError as e:
            raise HTTPException(e.status, e.detail, headers={'X-Article-Error': e.code}) from e
        return text

    def prediction_context(predictor, model, text, latency_ms):
        active, name, role = describe_model(predictor, model, app.state.default_id)
        return {
            'model_id': active, 'model_name': name, 'model_role': role,
            'model_note': MODEL_NOTES.get(role) if role else None,
            'latency_ms': round(float(latency_ms), 2),
            'language': guess_language(text),
            'published_comparison': [
                {**row, 'model_id': key, 'active': key == active} for key, row in PUBLISHED_PRIMARY.items()],
        }

    def predictions(p, texts):
        try:
            if not inference_lock.acquire(timeout=wait_limit):
                raise HTTPException(503, 'Inference queue busy; retry later', headers={'Retry-After': '1'})
            try:
                started = time.perf_counter()
                matrix = p.predict_proba(texts)
                latency_ms = (time.perf_counter() - started) * 1000
            finally:
                inference_lock.release()
            if len(matrix) != len(texts):
                raise ValueError('Invalid model result count')
            result = []
            for row in matrix:
                values = list(map(float, row))
                if (len(values) != 3 or any(not math.isfinite(v) or v < 0 or v > 1 for v in values)
                        or not math.isclose(sum(values), 1., abs_tol=1e-4)):
                    raise ValueError('Invalid model score distribution')
                result.append({'label': LABELS[max(range(3), key=lambda i: values[i])],
                               'scores': dict(zip(LABELS, values)), 'model_version': p.version})
            return result, latency_ms
        except HTTPException:
            raise
        except ArticleError as e:
            raise HTTPException(422, str(e), headers={'X-Article-Error': e.code}) from e
        except Exception as e:
            logging.getLogger(__name__).exception('Local inference failed')
            raise HTTPException(503, 'Local model inference unavailable') from e

    def available_predictor(model):
        if model is None:
            if app.state.predictor is not None:
                return app.state.predictor
            raise HTTPException(503, 'Local model artifact unavailable; run the documented artifact setup')
        if not inference_lock.acquire(timeout=wait_limit):
            raise HTTPException(503, 'Inference queue busy; retry later', headers={'Retry-After': '1'})
        try:
            if model not in app.state.predictors:
                app.state.predictors[model] = load_named_predictor(model)
            return app.state.predictors[model]
        except Exception as e:
            logging.getLogger(__name__).exception('Requested local model could not be loaded')
            raise HTTPException(503, 'Requested local model artifact unavailable') from e
        finally:
            inference_lock.release()

    @app.post('/predict', response_model=Prediction)
    def predict(payload: PredictRequest, model: ModelID | None = None):
        p = available_predictor(model)
        text = input_text(payload)
        rows, latency_ms = predictions(p, [text])
        return {**rows[0], **prediction_context(p, model, text, latency_ms),
                'input_policy': ARTICLE_POLICY if payload.url is not None else 'text-verbatim-v1',
                'scraped_excerpt': text[:400] if payload.url is not None else None}

    @app.post('/analyze', response_model=Analysis)
    def analyze(payload: PredictRequest, model: ModelID | None = None):
        from src.highlighting import MAX_SENTENCES, sentence_spans
        p = available_predictor(model)
        text = input_text(payload)
        spans = sentence_spans(text)
        selected = spans[:MAX_SENTENCES]
        result, latency_ms = predictions(p, [text, *[text[start:end] for start, end in selected]])
        highlights = [{'start': start, 'end': end, 'text': text[start:end],
                       'label': row['label'], 'scores': row['scores'],
                       'influence': max(row['scores'].values())}
                      for (start, end), row in zip(selected, result[1:])]
        return {**result[0], **prediction_context(p, model, text, latency_ms),
                'text': text, 'sentences': highlights,
                'input_policy': ARTICLE_POLICY if payload.url is not None else 'text-verbatim-v1',
                'total_sentences': len(spans), 'highlighting_limited': len(spans) > MAX_SENTENCES,
                'scraped_excerpt': text[:400] if payload.url is not None else None}
    return app

app = create_app()
