#!/bin/zsh
# Sync upstream (origin/main) via reverse-merge and push current branch to fork (serendipious/MTPLX).
set -euo pipefail

branch=$(git rev-parse --abbrev-ref HEAD)
if [[ "$branch" == "HEAD" ]]; then
  echo "error: detached HEAD; checkout a branch (e.g. main) first" >&2
  exit 1
fi

fork_url=$(git remote get-url fork 2>/dev/null || true)
if [[ "$fork_url" != *"serendipious/MTPLX"* ]]; then
  echo "error: remote 'fork' is not configured to serendipious/MTPLX (got: ${fork_url:-<unset>})" >&2
  exit 1
fi

echo "[sync] Fetching upstream origin (youssofal/MTPLX)..."
git fetch origin

upstream_commits=$(git log --oneline "HEAD..origin/main")
if [[ -n "$upstream_commits" ]]; then
  echo "[sync] Found upstream commits on origin/main:"
  echo "$upstream_commits"
  echo "[sync] Reverse-merging origin/main into $branch..."
  git merge --no-edit origin/main
  echo "[sync] Reverse-merge complete. Re-run tests before/after if native or core files changed."
else
  echo "[sync] Already up to date with origin/main (0 new upstream commits)."
fi

echo "[sync] Pushing $branch -> fork/$branch ($fork_url)..."
git push -u fork "$branch"
echo "[sync] Done."
