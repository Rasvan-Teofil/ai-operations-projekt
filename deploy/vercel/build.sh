#!/bin/sh
# Copy the course frontend into Vercel's output. The source files stay put.
set -eu
cd "$(dirname "$0")"
out="${OUTPUT_DIR:-public}"
mode="${SENTIMENT_FRONTEND_MODE:-proxy}"
rm -rf "$out"
mkdir -p "$out/static"
cp -a ../../app/static/. "$out/static/"
cp ../../app/static/index.html "$out/index.html"

if [ "$mode" = "direct" ]; then
  base="${HF_SPACE_URL:?Set HF_SPACE_URL to the public Space URL}"
  case "$base" in
    http://*|https://*) ;;
    *) echo "HF_SPACE_URL must start with http:// or https://" >&2; exit 1 ;;
  esac
else
  if [ "$mode" != "proxy" ]; then
    echo "SENTIMENT_FRONTEND_MODE must be proxy or direct" >&2
    exit 1
  fi
  base="/api/hf"
fi
case "$base" in
  *hf_*|*\'*|*\"*) echo "Refusing to embed a token or quote in the frontend" >&2; exit 1 ;;
esac
base=$(printf '%s' "$base" | sed 's:/*$::')
INJECT_BASE="$base" OUT_DIR="$out" node --input-type=module << 'EOF'
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
const oldLine = "window.SENTIMENT_API_BASE = window.SENTIMENT_API_BASE || '';";
const next = `window.SENTIMENT_API_BASE = '${process.env.INJECT_BASE}';`;
for (const file of ['index.html', 'static/index.html', 'static/licenses.html'].map((name) => join(process.env.OUT_DIR, name))) {
  if (!existsSync(file)) continue;
  const text = readFileSync(file, 'utf8');
  if (!text.includes(oldLine)) throw new Error('API base placeholder missing in ' + file);
  writeFileSync(file, text.replaceAll(oldLine, next));
}
EOF
echo "Frontend mode: $mode"
