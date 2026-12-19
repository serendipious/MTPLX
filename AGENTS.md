# MTPLX Fork & Upstream Sync Rules

## Git Remotes & Push Policy
- **All local work and pushes MUST target the personal fork remote `fork`** (`https://github.com/serendipious/MTPLX.git`), never upstream `origin` (`https://github.com/youssofal/MTPLX.git`, whose push URL is intentionally set to `DISABLED`).
- Default branch `main` tracks `fork/main`.

## Mandatory Upstream Reverse-Merge Before Every Push
Every time changes are pushed to `fork`:
1. Fetch upstream: `git fetch origin`
2. Scan for new upstream commits: `git log --oneline HEAD..origin/main`
3. If `origin/main` has new commits, **reverse-merge `origin/main` into the current branch** (`git merge origin/main`), resolve any conflicts while preserving our M4 Max Dual-Tier / Metal / RSI optimizations, re-run affected tests (and rebuild `native/build.sh` if C++/Metal files changed), and commit the merge.
4. Push to `fork` (e.g. `git push fork main` or run `./tools/sync_and_push_fork.sh`).
