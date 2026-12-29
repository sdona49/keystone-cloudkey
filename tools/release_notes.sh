#!/bin/bash
# Print a release's part of CHANGELOG.md, and fail if it has none:   bash tools/release_notes.sh v0.1.15-cloudkey.1
set -euo pipefail
tag=${1:?which version?}
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+-cloudkey\.[0-9]+$ ]] || { echo "$tag is not named like v0.1.15-cloudkey.1" >&2; exit 1; }
notes=$(awk -v t="$tag" '/^## /{on=($2==t); next} on' "$(dirname "$0")/../CHANGELOG.md")
[ -n "${notes//[[:space:]]/}" ] || { echo "CHANGELOG.md has nothing about $tag" >&2; exit 1; }
printf '%s\n' "$notes" | sed '/./,$!d'
