#!/bin/bash
# Print the shared AGENTS.md from belambert/agents into the session context.
set -euo pipefail

# local machines already link AGENTS.md into ~/.claude
[ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || exit 0

repo=https://github.com/belambert/agents
attached="$(dirname "${CLAUDE_PROJECT_DIR:-$PWD}")/agents"
cache="$HOME/.cache/belambert-agents"

# prefer the clone a session makes when the repo is attached to it
if [ -f "$attached/AGENTS.md" ]; then
  dir="$attached"
elif [ -d "$cache/.git" ]; then
  dir="$cache"
  timeout 20 git -C "$dir" pull -q --ff-only >/dev/null 2>&1 \
    || echo "session-start: could not update $dir; using the cached AGENTS.md" >&2
elif timeout 60 git clone -q --depth 1 "$repo" "$cache" >/dev/null 2>&1; then
  dir="$cache"
else
  # a missing file must not block the session
  echo "session-start: could not fetch $repo; add it to this session's repositories" >&2
  exit 0
fi

echo "The user's own instructions, from $repo (AGENTS.md):"
echo
cat "$dir/AGENTS.md"
