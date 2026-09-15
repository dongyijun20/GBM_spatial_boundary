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

Private repo: https://github.com/dongyijun20/GBM_spatial_boundary (`main`).

The `code/` submodule URL is the HPC-local path `../code` (`~/code`). Cloning this GitHub repo on another machine will **not** fetch `code/` until that sibling repo exists locally (or the submodule URL is pointed at a published git remote). On this HPC, keep using:

```bash
git -c protocol.file.allow=always submodule update --init --recursive
```
