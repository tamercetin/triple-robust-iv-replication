# Installing this snapshot in a private GitHub repository

After extracting the archive, open a terminal in the directory containing README.md. With the GitHub CLI installed and signed into the intended personal GitHub account, run:

```sh
gh auth status
git init -b main
git add .
git commit -m "Add Triple-Robust IV replication package"
gh repo create triple-robust-iv-replication --private --source=. --remote=origin --push
gh repo view --json nameWithOwner,visibility,url
```

If the repository already exists, do not run the create command or force-push. Inspect the existing repository and choose the intended branch. The snapshot should remain private until the exact manuscript version and any third-party materials have been cleared for public release. No license or collaborator access is set by this package.
