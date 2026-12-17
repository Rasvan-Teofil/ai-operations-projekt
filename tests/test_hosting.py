"""Hosting add-ons: CORS stays off locally, weights are chosen by env, the Vercel proxy adds a token."""
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as api

ROOT = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


weights = load_module(ROOT / 'deploy/hf-space/fetch_weights.py', 'fetch_weights')


def test_cors_is_off_unless_configured(monkeypatch):
    monkeypatch.delenv('SENTIMENT_CORS_ORIGINS', raising=False)
    monkeypatch.setattr(api, 'load_predictor', lambda: (_ for _ in ()).throw(FileNotFoundError('none')))
    with TestClient(api.create_app()) as client:
        response = client.get('/health', headers={'Origin': 'https://demo.vercel.app'})
    assert response.status_code == 200
    assert 'access-control-allow-origin' not in response.headers


def test_cors_allows_only_the_configured_origin(monkeypatch):
    monkeypatch.setenv('SENTIMENT_CORS_ORIGINS', 'https://demo.vercel.app, https://preview.vercel.app')
    monkeypatch.setattr(api, 'load_predictor', lambda: (_ for _ in ()).throw(FileNotFoundError('none')))
    with TestClient(api.create_app()) as client:
        allowed = client.get('/health', headers={'Origin': 'https://demo.vercel.app'})
        other = client.get('/health', headers={'Origin': 'https://elsewhere.example'})
    assert allowed.headers['access-control-allow-origin'] == 'https://demo.vercel.app'
    assert 'access-control-allow-origin' not in other.headers


def test_weight_plan_uses_the_model_repo_or_the_base_encoder(tmp_path):
    plan = weights.planned_downloads({'HF_MODEL_REPO': 'team/article-minilm128', 'HF_MODEL_REVISION': 'main'}, tmp_path)
    assert plan[0]['repo'] == 'team/article-minilm128'
    assert plan[0]['dest'] == tmp_path / 'models/next_stage/final/minilm128'
    with pytest.raises(ValueError):
        weights.planned_downloads({'HF_MODEL_REPO': 'https://example.com/weights'}, tmp_path)
    fallback = weights.planned_downloads({}, tmp_path)
    assert fallback[0]['repo'] == weights.BASE_REPO
    assert fallback[0]['revision'] == weights.BASE_REVISION
    present = tmp_path / 'models/minilm_base'
    present.mkdir(parents=True)
    (present / 'config.json').write_text('{}')
    (present / 'model.safetensors').write_bytes(b'x')
    assert weights.planned_downloads({}, tmp_path) == []


def test_frontend_build_switches_proxy_and_direct_without_a_token(tmp_path, monkeypatch):
    script = ROOT / 'deploy/vercel/build.sh'
    env = {**os.environ, 'OUTPUT_DIR': str(tmp_path / 'proxy'), 'SENTIMENT_FRONTEND_MODE': 'proxy'}
    env.pop('HF_TOKEN', None)
    subprocess.run(['sh', str(script)], check=True, cwd=ROOT / 'deploy/vercel', env=env)
    page = (tmp_path / 'proxy/index.html').read_text()
    assert "window.SENTIMENT_API_BASE = '/api/hf';" in page
    assert 'hf_' not in page
    direct = tmp_path / 'direct'
    env.update(OUTPUT_DIR=str(direct), SENTIMENT_FRONTEND_MODE='direct', HF_SPACE_URL='https://example.hf.space/')
    subprocess.run(['sh', str(script)], check=True, cwd=ROOT / 'deploy/vercel', env=env)
    assert "window.SENTIMENT_API_BASE = 'https://example.hf.space';" in (direct / 'index.html').read_text()
    leaked = env | {'HF_SPACE_URL': 'https://example.hf.space/?token=hf_secret'}
    refused = subprocess.run(['sh', str(script)], cwd=ROOT / 'deploy/vercel', env=leaked, capture_output=True, text=True)
    assert refused.returncode != 0


def test_vercel_proxy_adds_the_token_server_side():
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is required to execute the Vercel route')
    script = r'''
import { createServer } from 'node:http';
import handler from './deploy/vercel/api/index.mjs';
const seen = [];
const server = createServer((req, res) => {
  let body = '';
  req.on('data', (chunk) => { body += chunk; });
  req.on('end', () => {
    seen.push({ url: req.url, authorization: req.headers.authorization || '', body });
    if (req.url === '/health') {
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }
    res.setHeader('content-type', 'application/json');
    res.setHeader('x-article-error', 'none');
    res.end(JSON.stringify({ label: 'negative' }));
  });
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const port = server.address().port;
process.env.HF_SPACE_URL = `http://127.0.0.1:${port}`;
process.env.HF_TOKEN = 'hf_test_token_not_for_git';
const health = await handler.fetch(new Request(`http://vercel.local/api/hf/health`));
const predict = await handler.fetch(new Request(`http://vercel.local/api/hf/predict`, {
  method: 'POST', headers: { 'content-type': 'application/json', authorization: 'Bearer visitor' },
  body: JSON.stringify({ text: 'Hallo' }),
}));
const healthBody = await health.text();
const predictBody = await predict.text();
const leaked = health.headers.get('authorization') || predict.headers.get('authorization') || '';
console.log(JSON.stringify({
  healthStatus: health.status,
  healthBody,
  predictStatus: predict.status,
  predictBody,
  predictHeader: predict.headers.get('x-article-error'),
  seen,
  leaked,
}));
server.close();
'''
    completed = subprocess.run(
        ['node', '--input-type=module', '-e', script],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    report = json.loads(completed.stdout)
    assert report['healthStatus'] == 200
    assert json.loads(report['healthBody'])['status'] == 'ok'
    assert 'hf_test_token_not_for_git' not in report['healthBody']
    assert report['predictStatus'] == 200
    assert report['predictHeader'] == 'none'
    assert report['leaked'] == ''
    assert [row['authorization'] for row in report['seen']] == ['Bearer hf_test_token_not_for_git'] * 2
    assert json.loads(report['seen'][1]['body']) == {'text': 'Hallo'}
    assert report['seen'][1]['authorization'] != 'Bearer visitor'
