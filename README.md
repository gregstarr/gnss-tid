# gnss-tid

Detect traveling ionospheric disturbances (TIDs) from GNSS-derived total
electron content (TEC). The pipeline projects scattered receiver-satellite
observations onto a local 2-D grid, builds detrended TEC images at candidate
ionospheric-piercing-point (IPP) heights, runs rolling-window FFTs to focus on
the height that maximises spectral power, and fits a circular-wavefront source
(centre, wavelength, phase) across all time slices.

## Synthetic experiments

The [default experiment](apps/conf/exp_config.yaml) reconstructs images from
irregular observations of a moving wave packet. Inspect all effective settings
without starting Dask, then try two trials with three epochs each.

```sh
uv run python apps/synthetic_exp.py --cfg job --resolve
uv run python apps/synthetic_exp.py n_trials=2 sampler.end_time=2025-01-01T00:02:00
```

The default run writes ten trials to `results/<run>/images.zarr`. Add
`estimate=true` to also write detector output to `results.zarr`.

Each `random_spatial` trial samples a new evolving density field and point
locations. Each `orbit_gnss` trial generates a new network, except for explicitly
supplied receiver or satellite coordinates. Grid and recorded GNSS runs use
the input coordinates. The experiment `seed` controls wave parameters, noise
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
| `batch_size` | Trials estimated together. Generation follows this value unless separately overridden. |

[Common settings](apps/conf/experiment/default.yaml) include the schedule,
noise, estimator and output defaults. Use `--config-name exp_grid` for direct
grid sampling or `exp_grid_multi_source` for two sources. The three smaller
presets (`exp_grid_smoke`, `exp_orbit_smoke`, `exp_real_gnss_smoke`) inherit
[a fixed wave](apps/conf/experiment/smoke.yaml). The recorded GNSS preset
requires `sampler.files`. The multi-source and smoke presets discard successful
run products unless you pass `save=true`.

### Reconstruction and reproducibility

The random-spatial preset uses **20 RBF neighbors**. For comparisons with
earlier 50-neighbor runs, pass `image.image_maker.neighbors=50`. New image
stores record `image_maker` and, where configured, `image_neighbors`. The
neighbor setting changes the interpolation, while the independently seeded
observations, wave parameters and noise stay the same.

The choice was checked on 12 paired trials using seed 1234. Each pair used
the same simulated observations from the full 3,000 km square and the same
noise. Reconstruction used the central 49 � 49 grid at 20 km spacing for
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

The Gaussian envelope accepts either `spreading_time_s` or a positive
`spreading_epsilon`. A fixed epsilon now derives the spreading time using
each trial's wave speed, packet speed ratio and longitudinal width. Earlier
versions silently ignored fixed epsilon values. Omit both to disable spreading.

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
