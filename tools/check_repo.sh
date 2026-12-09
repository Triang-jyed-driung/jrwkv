#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python - <<'PY'
import ast
from pathlib import Path

static_data = {'vocab_data.hpp', 'trie_data.hpp'}
runtime = sorted(path for path in Path('jrwkv').rglob('*')
                 if path.suffix in {'.py', '.cpp', '.hpp', '.jinja'} and path.name not in static_data)
count = sum(len(path.read_text().splitlines()) for path in runtime)
for path in runtime:
    if path.suffix != '.py':
        continue
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        imports = ([a.name for a in node.names] if isinstance(node, ast.Import)
                   else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
        if any(name.split('.')[0] in {'safetensors', 'flashrwkv2', 'tokenizers'} for name in imports):
            raise SystemExit(f'Removed dependency imported by {path}:{node.lineno}')
print(f'jrwkv: {len(runtime)} Python/C++/Jinja files; {count}/2500 physical lines (including blanks/comments)')
for name in sorted(static_data):
    path = Path('jrwkv/tokenizers') / name
    print(f'{path}: static table data, excluded')
for directory in ('tests', 'examples', 'tools'):
    files = list(Path(directory).rglob('*.py'))
    lines = sum(len(path.read_text().splitlines()) for path in files)
    for path in files:
        ast.parse(path.read_text(), filename=str(path))
    print(f'{directory}: {lines} Python lines (outside runtime budget)')
if count >= 2500:
    raise SystemExit('Runtime must stay below 2500 physical lines')
PY
