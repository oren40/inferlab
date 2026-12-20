#!/usr/bin/env bash
# Post or update the single sticky inferlab PR comment. Requires GH_TOKEN and a PR event.
set -euo pipefail

body_file="${1:?usage: post_comment.sh COMMENT.md}"
marker='<!-- inferlab-ci:sticky -->'
repo="${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
pr="${INFERLAB_PR_NUMBER:-}"

if [ -z "$pr" ] && [ -n "${GITHUB_EVENT_PATH:-}" ] && [ -f "$GITHUB_EVENT_PATH" ]; then
  pr="$(python -c 'import json, os; d = json.load(open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8")); print((d.get("pull_request") or {}).get("number") or (d.get("issue") or {}).get("number") or "")')"
fi
if [ -z "$pr" ]; then
  echo "inferlab: no pull-request number in this event; comment not posted"
  exit 0
fi
if ! grep -qF "$marker" "$body_file"; then
  echo "inferlab: comment body has no sticky marker; refusing to post" >&2
  exit 1
fi

existing="$(gh api --paginate "repos/$repo/issues/$pr/comments?per_page=100" \
  --jq ".[] | select(.body | contains(\"$marker\")) | .id" | head -n 1 || true)"

if [ -n "$existing" ]; then
  python -c 'import json, sys; print(json.dumps({"body": open(sys.argv[1], encoding="utf-8").read()}))' \
    "$body_file" \
    | gh api --method PATCH "repos/$repo/issues/comments/$existing" --input - >/dev/null
  echo "inferlab: updated PR comment $existing"
else
  python -c 'import json, sys; print(json.dumps({"body": open(sys.argv[1], encoding="utf-8").read()}))' \
    "$body_file" \
    | gh api --method POST "repos/$repo/issues/$pr/comments" --input - >/dev/null
  echo "inferlab: posted PR comment on #$pr"
fi
