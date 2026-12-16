# Uploading this snapshot to the existing private repository

The target is `tamercetin/triple-robust-iv-replication`. Do not change its visibility or force-push. If the repository already has commits, stop and inspect them before uploading this snapshot.

For a freshly extracted local copy, run these commands from the folder containing README.md. They assume an authenticated GitHub CLI and an empty remote:

```sh
set -e
test "$(gh api user --jq .login)" = tamercetin
test "$(gh repo view tamercetin/triple-robust-iv-replication --json visibility --jq .visibility)" = PRIVATE
gh auth setup-git
url=https://github.com/tamercetin/triple-robust-iv-replication.git
refs="$(git ls-remote --heads --tags "$url")"
test -z "$refs"
git init -b main
git add .
git commit -m "Add Triple-Robust IV replication package"
git remote add origin "$url"
git push -u origin main
test "$(git ls-remote origin refs/heads/main | cut -f1)" = "$(git rev-parse HEAD)"
```
