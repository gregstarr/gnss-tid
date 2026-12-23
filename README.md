# gnss-tid

Detect traveling ionospheric disturbances (TIDs) from GNSS-derived total
electron content (TEC). The pipeline projects scattered receiver-satellite
observations onto a local 2-D grid, builds detrended TEC images at candidate
ionospheric-piercing-point (IPP) heights, runs rolling-window FFTs to focus on
the height that maximises spectral power, and fits a circular-wavefront source
(centre, wavelength, phase) across all time slices.

## Synthetic experiments

### Four small examples and an interactive viewer

Run all four examples or choose a single case. Each case generates six
trials with 21 frames, two minutes apart. Each trial draws a target SNR
uniformly from 0 to 25 dB for source 0 at unit envelope gain. Trials also vary
wavelength, period, amplitude and initial phase.
The suite uses simulated data only.

```sh
uv run python apps/synthetic_exp.py -m --config-name exp_demo output.root=./results/demo
uv run python apps/synthetic_exp.py --config-name exp_demo demo=rings
```

| Case | What to look for |
| --- | --- |
| `packet` | A Gaussian wave packet moves and broadens on a directly sampled grid with measurement noise. |
| `irregular` | The same packet and noise SD, with clustered samples and RBF interpolation. Compare against `packet` at the same trial and time. |
| `rings` | An elliptical packet starts 0–600 km from the wave origin, uniformly sampled along a random bearing. Distant packets may leave the grid. |
| `crossing` | Two planar waves overlap. A smoothly evolving random field modulates source 0. |

An optional fifth case uses recorded GNSS positions from 2015-03-25, 23:15–23:55 UTC.
It matches `packet` by trial and elapsed time, with synthetic dTEC on a 350 km shell
and the same 12-neighbor RBF interpolation as `irregular`. Run separately on Sagan:

```sh
uv run python apps/synthetic_exp.py --config-name exp_demo demo=recorded client=sagan output.root=/disk1/tid/users/starr/results/synthetic_random_snr_20261221
```

`noise.snr_db=[0,25]` sets the sampling bounds in dB. The experiment seed and
global trial ID determine the draw. Runs with the same seed and bounds share
targets by trial, even when their wave parameters or batch sizes differ. Before
interpolation, each trial uses Gaussian noise with standard deviation
`abs(amplitude_tecu[0]) / sqrt(2) * 10**(-target_snr_db / 20)` in TECU.
The store records `target_snr_db` and `noise_std_tecu` on `trial`.

- Sample SNR on any preset with a reference wave: `noise.std_tecu=null noise.snr_db=[0,25]`.
- Use fixed noise: `noise.snr_db=null noise.std_tecu=0.015`. Use zero for a clean grid.

### Medium suite on Sagan

`exp_medium` runs 8 trials per case with 41 frames at one-minute cadence over
40 minutes. The sweep uses `client=sagan` and saves to
`/disk1/tid/users/starr/results/synthetic_medium`:

```sh
uv run python apps/synthetic_exp.py --config-name exp_medium -m
```

It includes `packet`, `irregular`, `crossing`, and one `rings` case spanning
both near and far starting offsets (0–600 km). `mixed_packets` puts a circular
Gaussian packet and a planar Gaussian packet on intersecting paths.
`packet_field` is a single planar wave with an evolving random-field envelope
on a direct grid. `noise_only` is a 0.02 TECU Gaussian-noise control for false
positives. The `recorded_varied` case keeps the 2015-03-25 GNSS window and
varies the packet origins and headings across the recorded footprint. Use
`demo=<case>` without `-m` to run just one case.

### Viewing the runs

Each run saves `debug.png` beside `images.zarr`. The first, middle and
last frames of trial 0 share a color scale. Set `debug_plot=false` to skip it.
The suite keeps the resolved Hydra run settings and logs under
`<output.root>/hydra/`.

Run `uv sync --locked` to install the dashboard dependencies. To use the
dashboard in a browser without Jupyter, run this from the repository root:

```sh
uv run python apps/synthetic_dashboard.py
```

Open <http://127.0.0.1:5006/> and keep the terminal running. Press Ctrl+C
to stop the local server. You can pass a results path as the first argument
and use `--port` to change the port.

To use the same viewer in [JupyterLab or VS Code](synthetic_dashboard.ipynb),
select the project's `.venv` kernel and **Run All**. Restart the kernel
before rerunning after a code change. Keep it running while you explore.

The dashboard finds completed runs under `/disk1/tid/users/starr/results`
on Sagan or `./results` locally. Set the path (`DATA` in the notebook) to a suite directory, a run
directory or an `images.zarr` path to narrow the list. Keep the adjacent
`images.zarr_status.zarr` when copying data.

Below the maps, choose a **Run**, **Trial** and **Source**. Use the **Frame** player to
step through time or play the sequence. The readout lists every source and the
sampling details. The truth map marks the selected wave's origin and its current
one-sigma Gaussian envelope. All three dTEC maps use the output image's TECU
scale. Hover to read pixel values, then
zoom or pan in one map to compare the same area across the saved dTEC,
analytical truth, isolated source, envelope, local SNR and sample coverage.
The **Local SNR** map shows the selected source's cycle-mean power relative to
measurement noise before interpolation, using a fixed −30 to +30 dB color
scale. The readout shows the peak on the current grid and the RMS difference
between the output and analytical truth.

### Generation and estimation

The [generator](apps/synthetic_exp.py) writes images, measurement coverage
and the parameters of every wave to `results/<run>/images.zarr`. The
[estimator](apps/estimate_synthetic.py) reads these images independently.
To try two overlapping waves, generate two trials and replace `<run>` with
the printed run directory in the estimation commands.

```sh
uv run python apps/synthetic_exp.py --cfg job --resolve
uv run python apps/synthetic_exp.py --config-name exp_grid_multi_source n_trials=2
uv run python apps/estimate_synthetic.py input=results/<run>/images.zarr
uv run python apps/estimate_synthetic.py input=results/<run>/images.zarr block_size=24 output=results/<run>/patch24.zarr
```

The estimator writes `results.zarr` beside its input by default. Choose a new
`output` path to rerun it with different settings. Results record the
`input_store` and `detector_settings` attributes. Each app publishes its own
`<product>.zarr_status.zarr` marker after verifying the saved data. The
estimator rejects incomplete new image stores and existing output paths.
The old `estimate=true` switch has been removed.

The [default experiment](apps/conf/exp_config.yaml) reconstructs ten trials
from irregular observations of a moving wave packet.

Each `random_spatial` trial samples a new evolving density field and point
locations. `grid` and `real_gnss` runs reuse their input coordinates across trials.
The experiment `seed` controls wave parameters, noise
and simulated geometry. Each global trial number selects a separate NumPy
SeedSequence child for its geometry. The resulting `geometry_seed(trial)`
coordinate in `images.zarr` replaces the old run-wide attribute. Changing
batch sizes or Dask chunks preserves the draws. Simulated diagnostic filenames
include `_trial_<number>`.

| Setting | Effect |
| --- | --- |
| `scenario.sources` | Each source adds a wave. Use a scalar for a fixed parameter, a two-value range for a sampled parameter, or an empty source list for a noise control. |
| `sampler` | Sets the observation distribution and schedule. The wave reference time defaults to the first epoch. |
| `image.image_maker.neighbors` | Points used in each local RBF interpolation. Affects both runtime and reconstruction quality. |
| `image.image_maker.neighbor_radius` | Radius in km for counting observations in the density map. |
| `generation_batch_size` | Trials prepared together for each image write. Lower this to reduce peak memory. |
| `batch_size` | Trials estimated together in the separate estimation app. |

[Common settings](apps/conf/experiment/default.yaml) include the schedule,
noise and output defaults. [Estimator settings](apps/conf/estimate_synthetic.yaml)
control patch size, FFT, stride, smoothing and thresholds. Use
`--config-name exp_grid` for direct
grid sampling or `exp_grid_multi_source` for two sources. The smaller
presets (`exp_grid_smoke`, `exp_real_gnss_smoke`) inherit
[a fixed wave](apps/conf/experiment/smoke.yaml). The recorded GNSS preset
requires `sampler.files`. All presets retain images by default. Use
`save=false` only for disposable generation checks.

### Wave and envelope settings

Each `scenario.sources` entry specifies a `wave` of type `planar` or `circular`.
Omit `envelope` for uniform amplitude. Both carriers use the same two envelopes:

- `gaussian` requires positive `sigma_u_km` and `sigma_v_km`. The packet starts
  `center_u_km` from the wave origin along `wave.direction_deg` (default 0°, +x,
  counterclockwise) and moves at `speed_ratio` times the carrier speed. For a
  planar wave this bearing also sets the propagation direction. For a circular
  wave it orients the packet only; crests propagate radially. The store records
  the packet bearing separately as `packet_direction_rad`. Omit `spreading_time_s`
  for fixed widths. At that elapsed time both widths have grown by √2 and peak
  gain has fallen by the same factor.
- `random_field` varies smoothly in Cartesian space and time. Set patch size
  with `correlation_length_km` and persistence with `correlation_time_s`.
  `coverage` controls the approximate fraction above half gain. The generator
  derives `random_field_seed(trial, source)` from the experiment seed, source
  index and global trial ID, independently of the sampler and batch size.

Historical stores retain their original envelope equations in `grid_truth`.
For new runs, migrate flat `wave_type` to `scenario.sources`, use `circular`
for radial waves and remove random-field `motion` and `seed`. To convert a
fixed positive `spreading_epsilon` for a moving packet, set `spreading_time_s`
to `sigma_u_km * period_s / (spreading_epsilon * speed_ratio * wavelength_km)`.
With varying wave parameters, a fixed time range changes the spreading distribution.

### Ground truth at every pixel

The compact coordinates in `images.zarr` describe the waves before sampling.
The original aliases assumed one wavelength, period and direction per trial.
For simultaneous waves, `lam` (km), `tau` (minutes) and `dir` (radians
counterclockwise from +x) now have dimensions `(trial, source)`. A single
wave retains the original `(trial,)` aliases. A circular source has no
single direction, so its `dir` is NaN.

[grid_truth](src/gnss_tid/simulate/truth.py) evaluates the wave and envelope
equations at every image coordinate and window start. It uses the saved
reference epoch even when you select later times. The arrays are lazy, so
select a frame or a few variables before computing.

```python
import xarray as xr
from gnss_tid.simulate import grid_truth

with xr.open_zarr("results/<run>/images.zarr") as images:
    truth = grid_truth(images)
    frame = truth.sel(trial=0).isel(time=0).compute()
    first_wave = frame.sel(source=0)
    speed = first_wave.speed_m_s
    observed = frame.measurement_count > 0
```

| Dimensions | Fields and meaning |
| --- | --- |
| `trial, source, time, y, x` | `wavelength_km`, `period_s`, `speed_m_s` (phase speed), `direction_rad` (radial for a circular wave, undefined at its center) and `phase_rad`. |
| `trial, source, time, y, x` | `envelope` (unitless, 1 for an unbounded carrier), `local_amplitude_tecu` (signed amplitude times envelope), `source_dtec` and `snr_db`. |
| `trial, time, y, x` | `clean_dtec` sums the selected waves with their phases intact. It is zero for an empty source list. |
| `trial, time, y, x` | `measurement_count`, `measurement_density` and the detector's original `density`. Coverage is shared by all waves. |

For each source, `snr_db = 10 log10((A E)² / (2 σ²))` compares its local
cycle-mean signal power with the configured measurement noise variance.
It excludes other waves, interpolation and filtering. A noiseless nonzero
signal gives +∞, a zero signal with noise gives −∞, and zero over zero is
undefined. Physical truth remains available in gaps.

For scattered samples, `measurement_count` counts observations strictly
inside the configured radius at each pixel, including image edges, over the
whole image window. Dividing by the full disk area gives
`measurement_density` in observations/km² per window. The detector uses a
7 × 7 mean of counts, with NaNs at incomplete borders. Empty windows have
zero counts. Older scattered stores lack raw counts, so only detector
`density` is available there. Direct grids have one measurement per pixel,
with density equal to the reciprocal of cell area. Their detector
`density` remains a compatibility constant.

To compare truth with estimates at patch centers, use
`truth.sel(x=results.px, y=results.py)` with the opened estimates dataset.
Compare `period_s / 60` with `results.period` in minutes and `speed_m_s`
with the magnitude `abs(results.phase_velocity)`. Keep
the `source` axis when waves overlap or select the wave of interest.

### Reconstruction and reproducibility

The random-spatial preset uses **20 RBF neighbors**. For comparisons with
earlier 50-neighbor runs, pass `image.image_maker.neighbors=50`. New image
stores record `image_maker` and, where configured, `image_neighbors`. The
neighbor setting changes the interpolation, while the independently seeded
observations, wave parameters and noise stay the same.

The choice was checked on 12 paired trials using seed 1234. Each pair used
the same simulated observations from the full 3,000 km square and the same
noise. Reconstruction used the central 49 × 49 grid at 20 km spacing for
49 one-minute epochs. The timing covers interpolation and high-pass filtering.
It excludes geometry, density, storage and estimation.

| Neighbors | Seconds per trial | Wavelength error (km) | Period error (min) | Speed error (m/s) |
| --- | ---: | ---: | ---: | ---: |
| 50 | 10.54 | 9.19 | 1.54 | 10.69 |
| 20 | 5.55 | 9.35 | 1.54 | 10.82 |

Errors are the mean of each trial's median absolute error over finite estimates
in the nine spatial patches and 40 interior epochs. About 87% of period
estimates were finite in both cases. Recheck the trade-off for other sampling
densities, image extents or wave populations.

### Simulation code

Public imports remain available from [gnss_tid.simulate](src/gnss_tid/simulate/__init__.py).
The [physics](src/gnss_tid/simulate/physics.py) module defines waves and envelopes.
[Sampling](src/gnss_tid/simulate/sampling.py) and [GNSS](src/gnss_tid/simulate/gnss.py)
produce coordinates, and [geometry](src/gnss_tid/simulate/geometry.py) prepares
them for the [forward model](src/gnss_tid/simulate/forward.py).
[Noise](src/gnss_tid/simulate/noise.py) indexes random draws by trial and sample
position. [Datasets](src/gnss_tid/simulate/datasets.py) builds images and attaches
generating parameters. The legacy SNR-based grid functions in
[synthetic.py](src/gnss_tid/synthetic.py) reuse the same wave equations.

## Library usage

### `Local2D` projection

`Local2D` is a local-cartesian frame centered on a geodetic origin at IPP
height (km). All downstream geometry — the image grid, patch positions, and
the fitted source centre — lives in this frame, so the projection has to be
built once and shared between `get_data` and the image maker.

    import numpy as np
    from gnss_tid.coords import Local2D

    proj = Local2D.from_geodetic(lat=37.5, lon=-98.0, height=350.0)

Forward projection takes geodetic degrees to local `x, y` in km from the
origin:

    lat = np.array([40.0, 30.0])
    lon = np.array([-100.0, -90.0])
    x, y = proj.convert_from_spherical(lat, lon)

The inverse maps local coordinates back to geodetic, useful as a round-trip
check or for labelling plots with lat/lon:

    lat_back, lon_back = proj.convert_to_spherical(x, y)

Two example regions, projected:

| US | Polar |
|---|---|
| ![](image.png) | ![](image-1.png) |

### Image generation

Turning scattered observations into a gridded TEC image takes four pieces: the
observations themselves, a projection, an image maker, and a per-slice data
selector.

`load_observations` concatenates all matching files, applies the geographic
and time clips, masks rays below `el_min` degrees of elevation, and drops the
top `1 - q_thresh` fraction of TEC magnitudes as outliers. It returns a
DataFrame of observations with geodetic IPP coordinates and a receiver lookup
table:

    from gnss_tid.pointdata import load_observations, make_time_windows, get_data
    from gnss_tid.image import ScipyRbfImageMaker
    from gnss_tid.coords import Local2D

    obs, rx = load_observations(
        files=["/disk1/tid/2015/0325/*.nc"],
        lat_limits=(24.0, 51.0),
        lon_limits=(-126.0, -70.0),
        time_limits=("20150325_233500", "20150325_235500"),
        el_min=30,
        q_thresh=0.99,
    )

Build the projection at the center of the box, at the IPP height we'll work
at:

    proj = Local2D.from_geodetic(np.mean(lat_limits), np.mean(lon_limits), 350.0)

Configure the image maker. The arguments here match
`focus/image_maker/rbf.yaml`: a scattered-point RBF interpolator with a
Butterworth high-pass on the resulting raster and a density mask used by
downstream code to ignore sparse regions.

    maker = ScipyRbfImageMaker(
        hres=20,                # grid resolution (km / pixel)
        hp_freq=0.02,           # Butterworth high-pass cutoff (cycles / pixel)
        neighbor_radius=100.0,  # density-mask radius (km)
        neighbors=50,           # RBF neighborhood size
        kernel="multiquadric",
        smoothing=0.3,
    )

`initialize_from_bounds` projects the lat/lon box perimeter through `proj`,
takes the bounding box of the projected perimeter as the grid extent, and
populates `maker.xp`, `maker.yp`, and `maker.points`:

    maker.initialize_from_bounds(proj, lat_limits, lon_limits)

`make_time_windows` groups the observation timestamps into sliding
4-timestamp windows with stride 2. Each window is the set of observations
that will go into one image.

    windows = make_time_windows(obs, window=4, step=2)

`get_data` extracts a single window's observations, projects their IPPs at
`h=350 km` through `proj`, clips to the lat/lon box, and returns a DataFrame
with `x, y` (km) and a `dtec1` column:

    slice_df = get_data(
        obs, rx, windows[0], h=350.0,
        lat_limits=lat_limits, lon_limits=lon_limits, proj=proj,
    )

Finally, the image maker is callable: pass the projected `x, y, tec` arrays
and you get back an `xarray.Dataset` with two variables — `image (y, x)`, the
high-pass filtered TEC on the grid, and `density (y, x)`, the count of input
points within `neighbor_radius` of each pixel.

    img = maker(
        slice_df["x"].values,
        slice_df["y"].values,
        slice_df["dtec1"].values,
    )
    img.image.plot(vmin=-0.3, vmax=0.3, cmap="bwr")

### Patch FFT spectra

Once you have an image, you can run rolling 2-D FFTs over it to get the local
spatial spectrum at every patch. This is the core operation that drives
`run_spectral_focusing`.

First, build a 2-D Kaiser window. Applying it to each patch before the FFT
suppresses spectral leakage from the block edges. The reshape broadcasts the
same `(block_size, block_size)` window across the patch grid:

    from gnss_tid.fft import make_kaiser_2d
    from gnss_tid.spectral import compute_patch_spectra

    block_size = 32
    window = make_kaiser_2d(block_size, beta=1.0).reshape(
        1, 1, block_size, block_size,
    )

`compute_patch_spectra` slides a `block_size × block_size` window over the
image with the given stride, applies the Kaiser window, and FFTs each block.
With `block_step=16` you get 50 % overlap between neighbouring patches. The
output has dims `(py, px, ky, kx)`; the `kx` and `ky` coordinates are
wavenumbers in cycles/km, inferred from `img.x` spacing.

    spectra = compute_patch_spectra(
        img.image,
        block_size=block_size,
        block_step=16,
        window=window,
    )

To eyeball whether the peak at a given location is a real lobe rather than a
single noisy bin, slice out one patch's full 2-D spectrum:

    spectra.isel(px=10, py=10).plot()

For the more compact summary used by the rest of the pipeline — just the peak
power and peak wavenumber at each patch — pipe through
`gnss_tid.spectral.extract_patch_peaks(spectra)`, which returns `F`, `Fx`,
`Fy`, and a scalar `objective` (sum of `F` over patches).
