## Rules
- use uv for python management and running `uv add ...`, `uv run ...`
- use pytest for testing `uv run pytest ...`
- lint after changes `uv run ruff check --fix ...`
- format after changes `uv run ruff format ...`
- functions should have a complete docstring including inputs and outputs
- functions that have xarray dataarrays or datasets as inputs or outputs should document the expected variables, dims and coords in their docstrings
- For focused synthetic checks, run `uv run pytest tests/test_synthetic_exp.py tests/test_grid_truth.py tests/test_synthetic_dashboard.py`. If Tk fails on Windows, set `$env:MPLBACKEND = "Agg"` in PowerShell.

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
git ls-remote origin refs/heads/synthetic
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

Sync code through Git. Transfer results separately between local `./results/`
and Sagan's results root. Copy each Zarr store with its sibling
`<name>.zarr_status.zarr` completion marker and verify checksums after transfer.
Keep the suite's `hydra/` configs, overrides and logs for reproduction. Worker
and batch settings can differ by case.

On 2026-12-21 both checkouts and `origin/synthetic` pointed to `2eaa803`.
Sagan's Python 3.13 `.venv` points to `/disk1/tid/users/starr/uv/venv` and
includes PyArrow. An offline lock check can fail if the pinned Git revision
of `joblib` is uncached. Recheck the environment before running experiments.

## Synthetic experiments

Use the [README](README.md#synthetic-experiments) for generation commands and
the [dashboard](synthetic_dashboard.ipynb) to inspect saved images, truth and
coverage. Run all cells with the project `.venv` kernel and keep it running.
Each run also has a static `debug.png` preview.

On 2026-12-21 checksums matched across both machines for all ten `images.zarr`
stores and their markers (8,673 files). Neither suite had saved estimates.
Paths below are relative to each host's results root.

| Suite | Per case | Paired run directories |
| --- | --- | --- |
| `synthetic_demo_20261217_a2ea880` | 2 trials × 21 frames, 120 s cadence | `20261217_1315_packet`, `20261217_1316_irregular` |
| `synthetic_10x100_20261217_1324` | 10 trials × 100 frames, 30 s cadence | `20261217_1325_packet`, `20261217_1324_irregular` |

For the ten-trial detector comparison, reuse the larger pair on Sagan. `packet`
is the noiseless direct-grid reference. `irregular` uses the same waves with
clustered sampling, 0.015 TECU noise and 12-neighbor RBF interpolation, with
high-pass filtering off. The comparison measures their combined effect.

- `apps/synthetic_exp.py` generates images. `apps/estimate_synthetic.py`
  estimates saved images independently. On Sagan pass `client=sagan` and
  `input=/absolute/path/to/images.zarr`. The estimator writes `results.zarr`
  and its marker beside the input. Use a fresh `output=` for detector variants.
  Changing interpolation requires regenerating images. Reduce `generation_batch_size`
  or estimator `batch_size` independently to limit memory.
- For paired runs, hold trial count, seed and source definitions fixed. Verify
  saved source, trial, time and grid coordinates. Simulated geometry must stay
  independent per trial and reproducible across batch sizes and Dask chunks.
- For a single source, compare estimates at patch centers with
  `grid_truth(images).sel(source=0, x=estimates.px, y=estimates.py)` from
  `gnss_tid.simulate`. Select trials before computing large arrays. Compare
  wavelength in km, period against `period_s / 60` in minutes and
  `abs(phase_velocity)` against `speed_m_s`. Keep the source axis for overlapping
  waves until detections are matched to sources.
- Report median absolute error and valid fraction per variable. Also score
  matching patches and times valid in both runs. Truth remains defined in gaps.
  For scattered data, `measurement_count` is the raw count within the configured
  radius; detector `density` is a smoothed count with masked borders.

## Recorded GNSS

Use `apps/autofocus.py` and `apps/make_images.py` for measured dTEC. For a
synthetic wave on recorded geometry, `exp_real_gnss_smoke` inherits a 2025
schedule. Override both ISO timestamps and the observation loader's quoted
`YYYYMMDD_HHMMSS` strings. Preview on Sagan in Bash before launching:

```bash
uv run python apps/synthetic_exp.py --config-name exp_real_gnss_smoke \
  client=sagan output.root=/disk1/tid/users/starr/results \
  'sampler.files=[/disk1/tid/2015/0325/*.nc]' \
  sampler.start_time=2015-03-25T23:35:00 sampler.end_time=2015-03-25T23:55:00 \
  'sampler.time_limits=["20150325_233500","20150325_235500"]' \
  --cfg job --resolve
```
