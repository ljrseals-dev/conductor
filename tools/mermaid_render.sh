#!/usr/bin/env bash
# Render Mermaid diagrams to SVG (requires mermaid-cli / mmdc).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIAG="$ROOT/docs/diagrams"
OUT="$DIAG/rendered"
mkdir -p "$OUT"
if command -v mmdc >/dev/null 2>&1; then
  for f in "$DIAG"/*.mmd; do
    base=$(basename "$f" .mmd)
    mmdc -i "$f" -o "$OUT/${base}.svg"
    echo "wrote $OUT/${base}.svg"
  done
else
  echo "mmdc not found — install @mermaid-js/mermaid-cli to render diagrams"
  echo "diagrams remain as .mmd source under docs/diagrams/"
fi
