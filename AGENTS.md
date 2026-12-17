## Rules
- use uv for python management and running `uv add ...`, `uv run ...`
- use pytest for testing `uv run pytest ...`
- lint after changes `uv run ruff check --fix ...`
- format after changes `uv run ruff format ...`
- functions should have a complete docstring including inputs and outputs
- functions that have xarray dataarrays or datasets as inputs or outputs should document the expected variables, dims and coords in their docstrings

## Local development and Sagan runs

Develop and run small tests locally. Use `ssh sagan` for large experiments and
real GNSS data. The Linux checkout is `~/code/gnss-tid` (`/homes/starrgw1/code/gnss-tid`).
The login shell is `tcsh`. Use `bash` for Bash scripts and `tmux` for long jobs.

Before a run, compare the local and remote Git status and commit. Preserve
remote edits and verify the intended revision is on Sagan before syncing
dependencies with `uv sync --locked`. From PowerShell, these checks inspect the
existing environment and preview the job without starting workers.

```powershell
git status -sb
git rev-parse HEAD
ssh sagan 'cd ~/code/gnss-tid && git status -sb && git rev-parse HEAD && df -h . /disk1/tid && free -h && uptime'
ssh sagan 'cd ~/code/gnss-tid && uv run --offline --no-sync python -B apps/synthetic_exp.py --cfg job --resolve'
```

- Sagan has 16 physical cores (32 logical CPUs) and 124 GiB RAM. Check current
  load before choosing worker counts. Dask presets in `apps/conf/client/` include
  `client=sagan` (1 worker, 6 threads) and `client=sagan_exp` (4 workers, 1 thread
  each, 30 GiB per worker). Both run on the host that launches the app.
- Treat `/disk1/tid/YYYY/MMDD/*.nc` as read-only input. For example,
  `apps/autofocus.py event=20150325_short` selects `/disk1/tid/2015/0325/*.nc`
  (4,950 files). Match the observation dates when setting `sampler.files`.
- Home is only 10 GiB. Keep large outputs under `/disk1/tid/users/starr/results/`.
  On `synthetic`, pass `output.root=/disk1/tid/users/starr/results` to
  `apps/synthetic_exp.py` (default `./results`). For autofocus and image generation,
  set `hydra.run.dir` to a fresh directory there.

On 2026-12-17 Sagan was clean on `develop` at `0559bcf` (1,200 trials by default).
Local `synthetic` at `32159cb` (10 trials by default) was three commits ahead of
Sagan's checkout and two ahead of the `origin/synthetic` ref on both machines.
Sagan's Python 3.13 `.venv` points to `/disk1/tid/users/starr/uv/venv` and lacked
PyArrow, required by the newer Dask DataFrame code. Recheck after switching revisions.
