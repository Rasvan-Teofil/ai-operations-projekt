'use strict';
const $ = (id) => document.getElementById(id);
function apiBase() {
  return String(window.SENTIMENT_API_BASE || '').replace(/\/$/, '');
}
function apiUrl(path) {
  return apiBase() + (path.startsWith('/') ? path : '/' + path);
}
function retargetApiLinks() {
  const base = apiBase();
  if (!base) return;
  const roots = ['/comparison', '/project', '/licenses', '/docs', '/health', '/predict', '/analyze', '/models'];
  const isApiPath = (pathname) => roots.some((root) => pathname === root || pathname.startsWith(root + '/') || pathname.startsWith(root + '.'));
  for (const el of document.querySelectorAll('a[href], img[src]')) {
    const attr = el.tagName === 'IMG' ? 'src' : 'href';
    const value = el.getAttribute(attr);
    if (!value || /^[a-z][a-z0-9+.-]*:/i.test(value) || value.startsWith('#') || value.startsWith('/static') || value.startsWith('/api/')) continue;
    const pathname = value.split('#')[0].split('?')[0];
    if (isApiPath(pathname)) el.setAttribute(attr, base + value);
  }
}
const labels = ['negative', 'neutral', 'positive'];
const languageNames = {de: 'German', en: 'English', ja: 'Japanese', und: 'Not identified'};
const names = {minilm_v2:'MiniLM v2 · fine-tuned', linearsvc_v2:'LinearSVC v2 · reconstructed', qwen3_4b:'Qwen3 4B · local zero-shot'};
const examples = {
  negative: 'Das Unternehmen meldet einen Gewinneinbruch und kündigt weitere Entlassungen an.',
  neutral: 'The company will publish its annual report on Tuesday.',
  positive: 'The company reported record earnings and raised its outlook.',
  mixed: 'The company raised its forecast. The plant will close two lines next month.',
  japanese: '強い地震で多数の住宅が倒壊し、住民が負傷した。'
};
const articleErrors = {
  upstream_forbidden: 'The publisher refused automated access. Paste the article text to continue.',
  robots_denied: 'This site does not allow this article to be fetched automatically. Paste the text to continue.',
  robots_unavailable: 'The site’s access rules could not be checked. Try later or paste the article text.',
  upstream_timeout: 'The publisher took too long to respond. Try later or paste the text.',
  dns_failed: 'The article host could not be reached. Check the address or paste the text.',
  redirect_blocked: 'This address redirects to another page. Enter the final public article URL or paste the text.',
  access_page: 'The site returned a sign-in, access-check or error page. Paste the article text to continue.',
  extraction_failed: 'No readable article body was found in this layout. Paste the text to continue.',
  article_context_exceeded: 'This article exceeds the selected model’s full-text token limit. No text was classified or silently cut.',
  article_too_long: 'The article exceeds 20,000 characters. No text was classified or silently cut.',
  unsupported_content: 'The address did not return an HTML article. Paste the article text.',
  response_too_large: 'The publisher response is too large to fetch. Paste the article text.',
  transport_failed: 'The connection to the publisher failed. Try later or paste the text.',
  upstream_http: 'The publisher returned an error. Try later or paste the article text.'
};
let busy = false;
let modelRecords = [];
const defaultOption = () => $('model-choice').querySelector('option[value=""]');

function modelQuery() {
  return $('model-choice').value ? '?model=' + encodeURIComponent($('model-choice').value) : '';
}
function sourceKind() {
  return document.querySelector('[name=source]:checked').value;
}
function showError(message) {
  $('error').textContent = message;
  $('error').hidden = false;
}
function updateCount() {
  const length = $('text').value.length;
  $('char-count').textContent = `${length.toLocaleString('en-US')} / 20,000`;
}
function setSource(isText) {
  $('text-input').hidden = !isText;
  $('url-input').hidden = isText;
  $('text').disabled = !isText;
  $('text').required = isText;
  $('url').disabled = isText;
  $('url').required = !isText;
  $('error').hidden = true;
  $('paste-instead').hidden = true;
}
function polarityIndex(scores) {
  return Math.max(0, Math.min(100, Math.round(50 + 50 * (scores.positive - scores.negative))));
}
function percent(value) {
  return (100 * value).toFixed(1) + '%';
}

$('model-choice').addEventListener('change', checkHealth);
$('paste-instead').addEventListener('click', () => {
  const radio = document.querySelector('[name=source][value=text]');
  radio.checked = true;
  setSource(true);
  $('text').focus();
});
for (const radio of document.querySelectorAll('[name=source]')) {
  radio.addEventListener('change', () => setSource(sourceKind() === 'text'));
}
for (const button of document.querySelectorAll('[data-example]')) {
  button.addEventListener('click', () => {
    const radio = document.querySelector('[name=source][value=text]');
    radio.checked = true;
    setSource(true);
    $('text').value = examples[button.dataset.example];
    updateCount();
    $('text').focus();
  });
}
$('text').addEventListener('input', updateCount);
$('text').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    $('predict-form').requestSubmit();
  }
});
$('article-file').addEventListener('change', () => {
  const file = $('article-file').files[0];
  $('article-file').value = '';
  if (file) readUpload(file);
});

async function checkHealth() {
  try {
    const response = await fetch(apiUrl('/health') + modelQuery(), {cache: 'no-store'});
    if (!response.ok) throw new Error('Health request failed');
    const health = await response.json();
    const ready = health.model_loaded ? 'Model ready' : health.model_available ? 'Model will load on the first analysis' : 'Model unavailable';
    $('health').textContent = ready;
    $('health').dataset.state = health.model_loaded ? 'ok' : health.model_available ? 'wait' : 'error';
    const blank = defaultOption();
    if (health.model_role === 'prototype_stand_in') blank.textContent = 'API default · MiniLM base prototypes (fine-tuned head not installed)';
    else if (health.model_role === 'cpu_demo') blank.textContent = 'API default · MiniLM CPU demo';
    else if (health.model_role === 'research_selected') blank.textContent = 'API default · Qwen LoRA';
    else if (health.model_role === 'serving_selection') blank.textContent = 'API default · local serving selection';
    else blank.textContent = 'API default';
    $('loaded-model').textContent = health.model_loaded
      ? `Loaded: ${health.model_name || health.model_version || 'local model'}`
      : health.model_available
        ? 'The local artifact is on disk and will load when you analyze.'
        : 'No local weights were found. Copy the MiniLM artifact, or see the README for the optional public stand-in.';
    const selected = modelRecords.find((row) => row.id === ($('model-choice').value || health.model_id));
    $('context-policy').textContent = selected?.context_policy
      ? `${selected.context_policy} ${selected.evaluated_scope || ''}`.trim()
      : 'MiniLM averages 128-token chunks. Qwen rejects articles above 4,096 tokens instead of cutting the middle.';
  } catch (_) {
    $('health').textContent = 'Service unreachable';
    $('health').dataset.state = 'error';
  }
}

$('predict-form').addEventListener('submit', (event) => {
  event.preventDefault();
  runPrediction('/analyze');
});

async function runPrediction(endpoint) {
  if (busy) return;
  const source = sourceKind();
  const value = $(source).value.trim();
  if (!value) {
    showError('Enter text or one public article URL.');
    return;
  }
  busy = true;
  $('submit').disabled = true;
  $('model-choice').disabled = true;
  $('predict-form').setAttribute('aria-busy', 'true');
  $('submit').textContent = source === 'url' ? 'Fetching and analyzing…' : 'Analyzing…';
  $('sentence-section').hidden = true;
  $('error').hidden = true;
  $('paste-instead').hidden = true;
  $('prediction').hidden = true;
  $('result-title').textContent = 'Working…';
  delete $('result-title').dataset.label;
  $('result-help').textContent = source === 'url' ? 'Checking access and fetching the article.' : 'Classifying on this machine. No text is generated.';
  const started = performance.now();
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 90000);
  try {
    const response = await fetch(apiUrl(endpoint) + modelQuery(), {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({[source]: value}),
      signal: controller.signal
    });
    const data = await response.json();
    if (!response.ok) {
      const detail = typeof data.detail === 'string' ? data.detail : (data.detail || []).map((item) => item.msg).join('; ');
      const code = response.headers.get('X-Article-Error');
      throw new Error(articleErrors[code] || `HTTP ${response.status}: ${detail || 'Request failed'}`);
    }
    if (!labels.includes(data.label) || !labels.every((label) => Number.isFinite(data.scores?.[label]))) {
      throw new Error('The service returned an invalid prediction.');
    }
    renderPrediction(data, performance.now() - started, source === 'url');
    if (endpoint === '/analyze') renderHighlights(data);
  } catch (error) {
    showError(error.name === 'AbortError'
      ? 'The request exceeded 90 seconds. The service may still be finishing it; check the status before retrying.'
      : error.message);
    $('result-title').textContent = 'No result';
    $('result-help').textContent = 'Fix the request and try again.';
    $('paste-instead').hidden = source !== 'url';
  } finally {
    clearTimeout(timeout);
    busy = false;
    $('submit').disabled = false;
    $('model-choice').disabled = false;
    $('predict-form').setAttribute('aria-busy', 'false');
    $('submit').textContent = 'Analyze';
    await checkHealth();
  }
}

function renderPrediction(data, roundTripMs, fetched) {
  $('result-title').textContent = data.label[0].toUpperCase() + data.label.slice(1);
  $('result-title').dataset.label = data.label;
  $('result-help').textContent = 'Article-level class. Sentence colours below are separate predictions.';
  const polarity = polarityIndex(data.scores);
  const confidence = Math.max(...labels.map((label) => data.scores[label]));
  $('polarity-meter').setAttribute('aria-valuenow', String(polarity));
  $('polarity-meter').setAttribute('aria-valuetext', `${polarity} out of 100, derived from class scores`);
  $('polarity-marker').style.left = polarity + '%';
  $('polarity-readout').textContent = `Polarity index ${polarity} of 100. This is 50 + 50 × (positive − negative), not a calibrated score. Highest class score: ${percent(confidence)}.`;
  $('score-bars').replaceChildren();
  for (const label of labels) {
    const row = document.createElement('div');
    row.className = 'score-row';
    const heading = document.createElement('div');
    heading.className = 'score-label';
    const name = document.createElement('span');
    name.textContent = label;
    const value = document.createElement('span');
    value.textContent = percent(data.scores[label]);
    heading.append(name, value);
    const track = document.createElement('div');
    track.className = 'track';
    const fill = document.createElement('div');
    fill.className = 'fill';
    fill.dataset.label = label;
    fill.style.width = Math.max(0, Math.min(100, 100 * data.scores[label])) + '%';
    track.append(fill);
    row.append(heading, track);
    $('score-bars').append(row);
  }
  $('model-version').textContent = data.model_name ? `${data.model_name} · ${data.model_version}` : data.model_version;
  $('model-note').textContent = data.model_note || '';
  const language = data.language?.code ? languageNames[data.language.code] || data.language.code : 'Not reported';
  $('language-readout').textContent = `${language}. Guessed from script and function words, not a language-identification model.`;
  const modelMs = Number.isFinite(data.latency_ms) ? `${data.latency_ms.toFixed(0)} ms model time` : 'Model time unavailable';
  $('request-time').textContent = `${modelMs}; ${roundTripMs.toFixed(0)} ms round trip${fetched ? ', including the fetch' : ''}.`;
  renderPublished(data.published_comparison);
  $('excerpt').textContent = data.scraped_excerpt || '';
  $('excerpt').hidden = !data.scraped_excerpt;
  $('prediction').hidden = false;
}

function renderPublished(rows) {
  const list = $('published-live');
  list.replaceChildren();
  for (const row of rows || []) {
    const item = document.createElement('li');
    item.dataset.active = String(Boolean(row.active));
    const name = document.createElement('span');
    name.textContent = row.role === 'cpu_demo' ? 'MiniLM CPU demo' : 'Qwen LoRA';
    const score = document.createElement('strong');
    score.textContent = Number(row.de_en_macro_f1).toFixed(4);
    item.append(name, document.createTextNode(' '), score);
    list.append(item);
  }
}

function renderHighlights(data) {
  const container = $('highlighted-text');
  container.replaceChildren();
  const ranked = (data.sentences || []).map((sentence, index) => ({sentence, index}))
    .sort((a, b) => (b.sentence.influence || 0) - (a.sentence.influence || 0))
    .slice(0, 3);
  const strong = new Set(ranked.map((item) => item.index));
  $('sentence-scores').textContent = 'Select a coloured sentence to read its class scores.';
  const decisive = $('decisive');
  decisive.replaceChildren();
  if (!ranked.length) {
    const empty = document.createElement('li');
    empty.textContent = 'No separate sentence was returned.';
    decisive.append(empty);
  }
  ranked.forEach((item, rank) => {
    const line = document.createElement('li');
    const mark = document.createElement('span');
    mark.className = 'chip';
    mark.dataset.label = item.sentence.label;
    mark.textContent = item.sentence.label;
    const body = document.createElement('span');
    body.textContent = ` ${item.sentence.text} · highest class score ${percent(item.sentence.influence || 0)}`;
    line.append(mark, body);
    line.dataset.rank = String(rank + 1);
    decisive.append(line);
  });
  // Python offsets count Unicode code points; Array.from also handles emoji correctly.
  const characters = Array.from(data.text);
  let cursor = 0;
  data.sentences.forEach((sentence, index) => {
    container.append(document.createTextNode(characters.slice(cursor, sentence.start).join('')));
    const mark = document.createElement('mark');
    mark.dataset.label = sentence.label;
    if (strong.has(index)) mark.dataset.strong = 'true';
    mark.tabIndex = 0;
    const description = `${sentence.label}: ` + labels.map((label) => `${label} ${percent(sentence.scores[label])}`).join(', ');
    mark.textContent = characters.slice(sentence.start, sentence.end).join('');
    mark.title = description;
    mark.setAttribute('aria-label', `${mark.textContent} — ${description}`);
    for (const event of ['focus', 'mouseenter', 'click']) {
      mark.addEventListener(event, () => { $('sentence-scores').textContent = description; });
    }
    container.append(mark);
    cursor = sentence.end;
  });
  container.append(document.createTextNode(characters.slice(cursor).join('')));
  $('highlight-limit').hidden = !data.highlighting_limited;
  $('highlight-limit').textContent = data.highlighting_limited
    ? `Highlighted the first ${data.sentences.length} of ${data.total_sentences} sentences. The rest is uncoloured and was not classified separately.`
    : '';
  $('sentence-section').hidden = false;
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = '';
  let quote = false;
  for (let i = 0; i < text.length; i += 1) {
    const character = text[i];
    if (quote) {
      if (character === '"') {
        if (text[i + 1] === '"') { cell += '"'; i += 1; }
        else quote = false;
      } else cell += character;
    } else if (character === '"') quote = true;
    else if (character === ',') { row.push(cell); cell = ''; }
    else if (character === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; }
    else if (character !== '\r') cell += character;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows.filter((item) => item.some((value) => value.trim()));
}

async function readUpload(file) {
  if (file.size > 1000000) {
    showError('That file is over 1 MB. Paste a shorter article or a smaller CSV.');
    return;
  }
  const raw = await file.text();
  const lower = file.name.toLowerCase();
  if (lower.endsWith('.txt') || file.type.startsWith('text/plain')) {
    const radio = document.querySelector('[name=source][value=text]');
    radio.checked = true;
    setSource(true);
    $('text').value = raw.slice(0, 20000);
    updateCount();
    $('text').focus();
    $('batch-panel').hidden = true;
    return;
  }
  if (!lower.endsWith('.csv') && !file.type.includes('csv')) {
    showError('Upload a .txt article or a .csv file.');
    return;
  }
  const table = parseCsv(raw);
  if (!table.length) {
    showError('The CSV has no rows.');
    return;
  }
  let column = 0;
  let start = 0;
  const header = table[0].map((value) => value.trim().toLowerCase());
  const named = header.indexOf('text');
  if (named >= 0) { column = named; start = 1; }
  else if (header.some((value) => ['article', 'label', 'id', 'url'].includes(value))) start = 1;
  const texts = table.slice(start).map((item) => (item[column] || '').trim()).filter(Boolean);
  if (!texts.length) {
    showError('No article text was found in the CSV.');
    return;
  }
  await analyzeBatch(texts.slice(0, 8), texts.length > 8);
}

async function analyzeBatch(texts, truncated) {
  if (busy) return;
  busy = true;
  $('submit').disabled = true;
  $('batch-panel').hidden = false;
  $('batch-summary').textContent = truncated
    ? `Scoring the first 8 of the uploaded rows. The rest was not sent.`
    : `Scoring ${texts.length} ${texts.length === 1 ? 'row' : 'rows'}.`;
  $('batch-rows').replaceChildren();
  try {
    for (const text of texts) {
      const started = performance.now();
      const response = await fetch(apiUrl('/predict') + modelQuery(), {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text: text.slice(0, 20000)})
      });
      const data = await response.json();
      const row = document.createElement('tr');
      const preview = document.createElement('td');
      preview.textContent = text.length > 140 ? text.slice(0, 140) + '…' : text;
      const label = document.createElement('td');
      const timing = document.createElement('td');
      if (!response.ok || !labels.includes(data.label)) {
        label.textContent = 'Error';
        timing.textContent = typeof data.detail === 'string' ? data.detail : `HTTP ${response.status}`;
      } else {
        label.textContent = data.label;
        label.dataset.label = data.label;
        timing.textContent = Number.isFinite(data.latency_ms) ? `${data.latency_ms.toFixed(0)} ms` : `${(performance.now() - started).toFixed(0)} ms`;
      }
      row.append(preview, label, timing);
      $('batch-rows').append(row);
    }
  } finally {
    busy = false;
    $('submit').disabled = false;
  }
}

async function comparison() {
  try {
    const response = await fetch(apiUrl('/comparison'), {cache: 'no-store'});
    if (!response.ok) throw new Error('Recorded comparison is unavailable.');
    const data = await response.json();
    $('selected-model').textContent = `Selected by the recorded benchmark: ${names[data.selected] || data.selected}.`;
    $('comparison-rows').replaceChildren();
    for (const record of data.results) {
      const row = document.createElement('tr');
      row.dataset.selected = String(record.model === data.selected);
      for (const value of [names[record.model] || record.model, record.macro_f1_en.toFixed(4), record.macro_f1_de.toFixed(4), record.inference_ms_per_text.toFixed(3), (record.model_size_bytes / 1048576).toFixed(2)]) {
        const cell = document.createElement('td');
        cell.textContent = value;
        row.append(cell);
      }
      $('comparison-rows').append(row);
    }
  } catch (error) { $('selected-model').textContent = error.message; $('comparison-chart').hidden = true; }
}
async function loadModels() {
  try {
    const response = await fetch(apiUrl('/models'));
    if (!response.ok) throw new Error('Model list unavailable');
    const data = await response.json();
    modelRecords = data.models;
    const qualityChoice = data.article_research_choice || 'article_qwen_lora_v1';
    const fastChoice = data.article_fast_alternative || 'article_minilm_v1';
    const suggested = document.createElement('optgroup');
    suggested.label = 'Full-article study · DE / EN / JA';
    const candidates = document.createElement('optgroup');
    candidates.label = 'Experimental candidate · quality not independently evaluated';
    const archive = document.createElement('optgroup');
    archive.label = 'More methods and historical data versions';
    for (const model of data.models.slice().sort((a, b) => {
      const order = [fastChoice, qualityChoice];
      const rank = (id) => order.includes(id) ? order.indexOf(id) : 2;
      return rank(a.id) - rank(b.id);
    })) {
      const option = document.createElement('option');
      option.value = model.id;
      const role = model.id === fastChoice ? ' · CPU demo' : model.id === qualityChoice ? ' · research-selected' : '';
      option.textContent = model.name + role + (model.is_default ? ' · loaded default' : '') + (!model.available ? ' · unavailable' : '');
      option.disabled = !model.available;
      (model.comparison_group === 'full-article-v1' ? suggested : model.comparison_group === 'optimizer-candidate-v1' ? candidates : archive).append(option);
    }
    $('model-choice').append(suggested, candidates, archive);
    const requested = new URLSearchParams(window.location.search).get('model');
    if (requested && data.models.some((model) => model.id === requested && model.available)) {
      $('model-choice').value = requested;
    }
    await checkHealth();
  } catch (_) { /* The default predictor still works when model discovery fails. */ }
}
async function newsComparison() {
  try {
    const response = await fetch(apiUrl('/comparison/news-v3'), {cache: 'no-store'});
    if (!response.ok) throw new Error('AI news pilot results unavailable.');
    const data = await response.json();
    $('news-status').textContent = `${data.test_rows} historical shared test texts · Project-reviewed references.`;
    $('news-rows').replaceChildren();
    for (const record of data.results) {
      const row = document.createElement('tr');
      row.dataset.selected = String(record.model === data.pilot_leader);
      for (const value of [record.name, record.balanced_language_macro_f1.toFixed(4), record.macro_f1_de.toFixed(4), record.macro_f1_en.toFixed(4), record.inference_ms_per_text.toFixed(3), (record.model_size_bytes / 1048576).toFixed(2)]) {
        const cell = document.createElement('td');
        cell.textContent = value;
        row.append(cell);
      }
      $('news-rows').append(row);
    }
  } catch (error) { $('news-status').textContent = error.message; $('news-chart').hidden = true; }
}
async function expandedComparison() {
  try {
    const response = await fetch(apiUrl('/comparison/news-v4'), {cache: 'no-store'});
    if (!response.ok) throw new Error('Expanded data results unavailable.');
    const data = await response.json();
    const winner = data.results.find((row) => row.model === data.descriptive_leader);
    $('expanded-status').textContent = `${data.test_rows} historical shared v4 test texts · choice on that Test: ${winner?.name || data.descriptive_leader}.`;
    $('expanded-rows').replaceChildren();
    for (const record of data.results) {
      const row = document.createElement('tr');
      row.dataset.selected = String(record.model === data.descriptive_leader);
      for (const value of [record.name, record.balanced_language_macro_f1.toFixed(4), record.macro_f1_de.toFixed(4), record.macro_f1_en.toFixed(4), (100 * record.recall_positive).toFixed(1) + '%', record.inference_ms_per_text.toFixed(3), (record.model_size_bytes / 1048576).toFixed(2)]) {
        const cell = document.createElement('td');
        cell.textContent = value;
        row.append(cell);
      }
      $('expanded-rows').append(row);
    }
  } catch (error) { $('expanded-status').textContent = error.message; $('expanded-chart').hidden = true; }
}
async function llmComparison() {
  try {
    const response = await fetch(apiUrl('/comparison/news-v5'), {cache: 'no-store'});
    if (!response.ok) throw new Error('Matched-task LLM results unavailable.');
    const data = await response.json();
    const chosen = data.results.find((row) => row.model === data.descriptive_leader);
    $('llm-status').textContent = `${data.test_rows} new shared test texts · Project-reviewed references · descriptive choice: ${chosen?.name || data.descriptive_leader}.`;
    $('llm-try').href = '/?model=' + encodeURIComponent(data.descriptive_leader);
    $('llm-rows').replaceChildren();
    for (const record of data.results) {
      const row = document.createElement('tr');
      row.dataset.selected = String(record.model === data.descriptive_leader);
      for (const value of [record.name, record.balanced_language_macro_f1.toFixed(4), record.macro_f1_de.toFixed(4), record.macro_f1_en.toFixed(4), (100 * record.recall_positive).toFixed(1) + '%', record.inference_ms_per_text.toFixed(3), (record.model_size_bytes / 1048576).toFixed(2)]) {
        const cell = document.createElement('td');
        cell.textContent = value;
        row.append(cell);
      }
      $('llm-rows').append(row);
    }
    const prompt = data.paired_changes.find((row) => row.from === 'qwen3_4b' && row.to === 'qwen_news_v5');
    const tuned = data.paired_changes.find((row) => row.from === 'minilm_bf16_news_v4' && row.to === 'qwen_lora_v5');
    const signed = (value) => (value >= 0 ? '+' : '') + value.toFixed(4);
    $('llm-interpretation').textContent = `On this same Test: adapting the whole task prompt changes mean F1 by ${signed(prompt.mean_language_f1_delta)}; own Qwen LoRA versus unchanged MiniLM BF16 differs by ${signed(tuned.mean_language_f1_delta)}. The fixed rule chooses ${chosen?.name || data.descriptive_leader}; within 0.005 of best, latency then full size decide. Paired uncertainty intervals and all conditions remain in the report.`;
    const lora = data.results.find((row) => row.model === 'qwen_lora_v5');
    $('llm-cost').textContent = `LoRA updates 2.95 million parameters with a frozen 4B base; full-Train fitting took ${lora.training_seconds.toFixed(1)} seconds on this tower. Full size includes the base, profile and adapter, even though serving shares one base allocation. Six-example context cost is included in latency. These are normalized model scores, not calibrated confidence.`;
  } catch (error) { $('llm-status').textContent = error.message; $('llm-chart').hidden = true; $('llm-development-chart').hidden = true; }
}
async function fullArticleDevelopment() {
  try {
    const response = await fetch(apiUrl('/comparison/full-article-development'), {cache: 'no-store'});
    if (!response.ok) throw new Error('Full-article development results are unavailable.');
    const data = await response.json();
    const zero = data.out_of_fold.find((row) => row.model === 'qwen-zero');
    const lora = data.out_of_fold.find((row) => row.model === 'qwen-lora');
    $('full-article-development-status').textContent = `Training-only OOF agreement: Qwen news rubric ${zero.primary_score.toFixed(4)}; own Qwen LoRA ${lora.primary_score.toFixed(4)} mean DE/EN macro-F1. The small difference is descriptive; it is not a final-test result or evidence of 95% accuracy.`;
  } catch (error) {
    $('full-article-development-status').textContent = error.message;
    $('full-article-development-chart').hidden = true;
  }
}
async function fullArticleComparison() {
  try {
    const response = await fetch(apiUrl('/comparison/full-article'), {cache: 'no-store'});
    if (!response.ok) throw new Error('Full-article final comparison is unavailable.');
    const data = await response.json();
    const display = {frozen128: 'Frozen MiniLM + head', minilm128: 'Own MiniLM fine-tuning', 'qwen-zero': 'Qwen news rubric', 'qwen-lora': 'Own Qwen LoRA'};
    $('final-status').textContent = `${data.test_rows} full articles · 240 Train · development-selected: ${display[data.selected_on_development]}. Selection stayed fixed after Test.`;
    $('final-rows').replaceChildren();
    for (const record of data.models) {
      const row = document.createElement('tr');
      row.dataset.selected = String(record.model === data.selected_on_development);
      const ci = record.confidence_intervals_95.primary_score;
      const values = [display[record.model], record.primary_score.toFixed(4), `[${ci[0].toFixed(4)}, ${ci[1].toFixed(4)}]`, record.macro_f1_de.toFixed(4), record.macro_f1_en.toFixed(4), record.macro_f1_ja.toFixed(4), record.inference_ms_per_text.toFixed(2), (record.full_model_size_bytes / 1048576).toFixed(2)];
      for (const value of values) {
        const cell = document.createElement('td');
        cell.textContent = value;
        row.append(cell);
      }
      $('final-rows').append(row);
    }
    const selected = data.models.find((row) => row.model === data.selected_on_development);
    $('final-interpretation').textContent = `The preselected LoRA scores ${selected.primary_score.toFixed(4)} equal-weight DE/EN macro-F1 against the fixed references, subsequently checked by the project owner. The review does not change the recorded scores or establish 95% accuracy. Warm latency includes tokenization and complete-article inference, with model loading and URL fetching excluded. Model size includes Qwen base weights and adapter.`;
  } catch (error) { $('final-status').textContent = error.message; $('final-chart').hidden = true; }
}
retargetApiLinks();
updateCount();
checkHealth();
loadModels();
fullArticleComparison();
comparison();
newsComparison();
expandedComparison();
llmComparison();
fullArticleDevelopment();
