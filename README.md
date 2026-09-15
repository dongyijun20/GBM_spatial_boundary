# GBM_spatial_boundary

GBM spatial boundary analysis: tumor–normal interface structure, spatial transcriptomics, and related computational workflows.

## `code/` link

`code/` is a **git submodule** of the existing HPC analysis-script tree at [`/publicfs10/fs10-m9/home/m9s004832/code`](../code). That directory is a nested git repository (not a Unix symlink), so both folders share the same `code/` history without copying data.

| Location | Role |
|----------|------|
| `/publicfs10/fs10-m9/home/m9s004832/code` | Nested git repo (source working copy) |
| `/publicfs10/fs10-m9/home/m9s004832/GBM_spatial_boundary/code` | Git submodule of the same repo |

On this HPC, `code/` is linked with a relative submodule URL (`../code`). Git 2.38+ blocks `file://` clones unless you allow them:

```bash
git -c protocol.file.allow=always submodule update --init --recursive
```

The existing `~/code` tree is a legacy index of analysis scripts (mostly symlinks into `projects/*/scripts/`). New GBM spatial-boundary scripts can be added in that shared repo so both working copies stay in sync.

## GitHub

Local git is on branch `main`. A GitHub remote has not been created yet because this login node has no `gh` session (SSH key is not registered on GitHub; HTTPS credentials are empty). After logging in:

```bash
export http_proxy="${http_proxy:-http://172.18.1.1:8888}"
export https_proxy="${https_proxy:-http://172.18.1.1:8888}"
export PATH="$HOME/.local/bin:$PATH"
gh auth login --hostname github.com --git-protocol https --web
cd /publicfs10/fs10-m9/home/m9s004832/GBM_spatial_boundary
gh repo create GBM_spatial_boundary --private --source=. --remote=origin --push
```

`--private` matches `cisGRN`; several older repos under `dongyijun20` are public if you prefer `--public` instead.
