// Same-origin proxy for a private Hugging Face Space.
// HF_TOKEN stays in the Vercel environment. It is never written into the response.

const PREFIX = '/api/hf';
const FORWARDED = ['content-type', 'x-article-error', 'retry-after'];
const BODY_LIMIT = 2_000_000;

export function targetUrl(requestUrl, spaceUrl) {
  const incoming = new URL(requestUrl);
  const space = String(spaceUrl || '').replace(/\/$/, '');
  if (!space) throw new Error('HF_SPACE_URL is not set');
  let path = incoming.pathname;
  if (path !== PREFIX && !path.startsWith(PREFIX + '/')) {
    const error = new Error('Not found');
    error.status = 404;
    throw error;
  }
  const rest = path.slice(PREFIX.length) || '/';
  if (rest.includes('..')) {
    const error = new Error('Bad path');
    error.status = 400;
    throw error;
  }
  return space + rest + incoming.search;
}

export function upstreamHeaders(request, token) {
  const headers = new Headers();
  const contentType = request.headers.get('content-type');
  if (contentType) headers.set('content-type', contentType);
  const accept = request.headers.get('accept');
  if (accept) headers.set('accept', accept);
  if (token) headers.set('authorization', 'Bearer ' + token);
  return headers;
}

export default {
  async fetch(request) {
    if (!['GET', 'POST', 'OPTIONS'].includes(request.method)) {
      return new Response('Method not allowed', { status: 405 });
    }
    let target;
    try {
      target = targetUrl(request.url, process.env.HF_SPACE_URL);
    } catch (error) {
      return new Response(error.message, { status: error.status || 500 });
    }
    const headers = upstreamHeaders(request, process.env.HF_TOKEN || '');
    const init = { method: request.method, headers, redirect: 'manual' };
    if (request.method === 'POST') {
      const body = await request.arrayBuffer();
      if (body.byteLength > BODY_LIMIT) return new Response('Body too large', { status: 413 });
      init.body = body;
    }
    const upstream = await fetch(target, init);
    const out = new Headers();
    for (const name of FORWARDED) {
      const value = upstream.headers.get(name);
      if (value) out.set(name, value);
    }
    if ((upstream.headers.get('content-type') || '').includes('text/html')) {
      const html = (await upstream.text()).replaceAll(
        "window.SENTIMENT_API_BASE = window.SENTIMENT_API_BASE || '';",
        "window.SENTIMENT_API_BASE = '/api/hf';",
      );
      return new Response(html, { status: upstream.status, headers: out });
    }
    return new Response(upstream.body, { status: upstream.status, headers: out });
  },
};
