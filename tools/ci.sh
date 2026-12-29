#!/bin/bash
# Checks that need no Cloud Key. CI runs this on every change; run it yourself with: bash tools/ci.sh
set -euo pipefail
cd "$(dirname "$0")/.."; export PYTHONDONTWRITEBYTECODE=1
mapfile -t sh < <(git ls-files '*.sh'); mapfile -t py < <(git ls-files '*.py')

echo "== shell scripts"
for f in "${sh[@]}"; do bash -n "$f"; done
if command -v shellcheck >/dev/null; then shellcheck -S error "${sh[@]}"; else echo "shellcheck is not installed; skipped"; fi

echo "== python"
python3 - "${py[@]}" <<'P'
import ast, sys
for f in sys.argv[1:]:
    ast.parse(open(f, encoding="utf-8").read(), f)
# The Cloud Key's own Python is 3.4, and it runs button.py.
tree = ast.parse(open("deploy/bin/button.py", encoding="utf-8").read(), feature_version=(3, 4))
if any(isinstance(n, ast.JoinedStr) for n in ast.walk(tree)):
    sys.exit("deploy/bin/button.py: f-strings need Python 3.6, but the Cloud Key has 3.4")
P
python3 deploy/bin/button.py --check
python3 deploy/bin/local_ai.py --check

echo "== download lists"
bad=$(sed 's/#.*//' install/debs.txt install/wheels.txt install/models.txt install/binaries.txt <(cut -d' ' -f2- install/extras.txt) | grep -vE '^[0-9a-f]{64} [^ ]+( https://[^ ]+)?$|^[[:space:]]*$' || true)
[ -z "$bad" ] || { echo "lines without a checksum:"; echo "$bad"; exit 1; }

echo "== changelog"
for t in $(sed -n "s/^## \(v[^ ]*\).*/\1/p" CHANGELOG.md); do bash tools/release_notes.sh "$t" >/dev/null; done

echo "== script updates"
bash tools/test_script_updates.sh "$PWD/deploy" 2>&1 | grep -v 'syntax error' | sed -E 's/scripts [0-9a-f]{16}/scripts HASH/' |
  diff tools/test_script_updates.expected - || { echo "the updater behaves differently; see the lines above"; exit 1; }
echo "all checks passed"
