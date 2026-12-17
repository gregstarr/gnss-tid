import logging
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import xarray
from joblib import Parallel, delayed
from metpy import interpolate as mtpi
from scipy.interpolate import RBFInterpolator
from scipy.signal import convolve2d
from scipy.spatial import cKDTree
from skimage import filters

from .coords import Local2D
from .parallel_logging import WorkerChannel, worker_channels
from .pointdata import TimeWindow, get_data

logger = logging.getLogger(__name__)


class ImageMakerBase(ABC):
    def __init__(self, hres, hp_freq=0.05, neighbor_radius=100.0, **kwargs):
        """Store interpolation settings.

        ``hp_freq`` is the spatial Butterworth high-pass cutoff; ``None``
        bypasses the filter entirely (useful for controlled simulation
        experiments). Existing real-data callers keep the ``0.05`` default
        and their explicitly configured cutoffs.
        """
        self.kwargs = kwargs
        self.hp_freq = hp_freq
        self.hres = hres
        self.neighbor_radius = neighbor_radius
        self.points = None
        self.shape = None
        self.xp = None
        self.yp = None
        self.area: float | None = None

    def initialize_from_bounds(
        self,
        proj: Local2D,
        lat_limits: tuple[float, float],
        lon_limits: tuple[float, float],
        n_perim: int = 21,
    ) -> None:
        """Initialize the interpolation grid from geodetic bounds.

        Projects a dense perimeter of the lat/lon box through ``proj`` (the
        same local-cartesian frame the data will be projected into) and takes
        the cartesian bounding box of the projected perimeter as the grid
        extent.

        Args:
            proj: Shared local-cartesian projection; pass the same instance
                used by :func:`gnss_tid.pointdata.get_data` so the grid and
                the data are guaranteed to live in the same frame.
            lat_limits: ``(min_lat, max_lat)`` of the region of interest.
            lon_limits: ``(min_lon, max_lon)`` of the region of interest.
            n_perim: Number of samples per lat/lon edge.  Larger values give a
                tighter bounding box when the projection curves noticeably.
        """
        lat_edge = np.linspace(lat_limits[0], lat_limits[1], n_perim)
        lon_edge = np.linspace(lon_limits[0], lon_limits[1], n_perim)
        perim_lat = np.concatenate(
            [
                np.full(n_perim, lat_limits[0]),
                lat_edge,
                np.full(n_perim, lat_limits[1]),
                lat_edge,
            ]
        )
        perim_lon = np.concatenate(
            [
                lon_edge,
                np.full(n_perim, lon_limits[1]),
                lon_edge,
                np.full(n_perim, lon_limits[0]),
            ]
        )
        x, y = proj.convert_from_spherical(perim_lat, perim_lon)
        self.initialize_from_cartesian_bounds((x.min(), x.max()), (y.min(), y.max()))

    def initialize_from_cartesian_bounds(
        self, xlim: tuple[float, float], ylim: tuple[float, float]
    ) -> None:
        """Initialize a local Cartesian interpolation grid without a physical shell.

        Args:
            xlim: Finite increasing x bounds in projected kilometers.
            ylim: Finite increasing y bounds in projected kilometers.

        Returns:
            None; sets points, shape, xp, yp, and area metadata without imaging.
        """
        for name, bounds in (("xlim", xlim), ("ylim", ylim)):
            if (
                len(bounds) != 2
                or not np.isfinite(bounds).all()
                or bounds[0] >= bounds[1]
            ):
                raise ValueError(f"{name} must contain two finite increasing values")
        boundary_coords = {
            "west": float(xlim[0]),
            "east": float(xlim[1]),
            "south": float(ylim[0]),
            "north": float(ylim[1]),
        }
        for k, v in boundary_coords.items():
            logger.info("image boundary %s: %.2f", k, v)
        x_grid, y_grid = mtpi.grid.generate_grid(self.hres, boundary_coords)
        self.points = mtpi.grid.generate_grid_coords(x_grid, y_grid)
        self.shape = x_grid.shape
        self.xp = x_grid[0]
        self.yp = y_grid[:, 0]
        self.area = float(
            (boundary_coords["east"] - boundary_coords["west"])
            * (boundary_coords["north"] - boundary_coords["south"])
        )

    @abstractmethod
    def _interpolate(self, x: np.ndarray, y: np.ndarray, tec: np.ndarray) -> np.ndarray:
        """Return interpolated values at ``self.points`` as a flat array."""

    def __call__(self, x: np.ndarray, y: np.ndarray, tec: np.ndarray) -> xarray.Dataset:
        """Return image and density on initialized ``(y, x)`` grid coordinates.

        Args:
            x, y: Paired concrete observation coordinates in kilometers.
            tec: Concrete observation values in TECU.

        Returns:
            Dataset containing image and smoothed density, both on ``(y, x)``.
        """
        img = self.image_only(x, y, tec)
        img = xarray.DataArray(img, coords=[self.yp, self.xp], dims=["y", "x"])
        w = self.get_data_density(x, y, self.neighbor_radius)
        return xarray.Dataset({"image": img, "density": w})

    def image_only(self, x: np.ndarray, y: np.ndarray, tec: np.ndarray) -> np.ndarray:
        """Interpolate and filter one complete frame without computing density.

        Args:
            x, y: Paired concrete observation coordinates in kilometers.
            tec: Concrete observation values in TECU.

        Returns:
            NumPy image with initialized ``shape`` and complete filter boundaries.
        """
        if self.points is None:
            raise RuntimeError(
                "ImageMaker not initialized; call initialize_from_bounds() first"
            )

        img = self._interpolate(x, y, tec).reshape(self.shape)
        img[np.isnan(img)] = 0
        if self.hp_freq is not None:
            img = filters.butterworth(img, self.hp_freq, high_pass=True)
        return img

    def get_data_density(
        self, x: np.ndarray, y: np.ndarray, threshold: float
    ) -> xarray.DataArray:
        """Count nearby observations for every image-grid point.

        Args:
            x: One-dimensional projected x coordinates of observations, in the
                same units and frame as ``self.points``.
            y: One-dimensional projected y coordinates of observations, paired
                with ``x`` and in the same frame.
            threshold: Strict neighbor radius in projected-coordinate units.

        Returns:
            DataArray with dimensions ``(y, x)`` and the image grid's spatial
            coordinates. Each value is the rolling-mean count of observations
            strictly closer than ``threshold`` to the corresponding grid point.
        """
        density, _ = self.density_and_counts(x, y, threshold)
        return xarray.DataArray(density, coords=[self.yp, self.xp], dims=["y", "x"])

    def density_and_counts(self, x, y, threshold):
        """Compute detector support and actual observation counts in one query.

        Args:
            x, y: Paired observation positions in Cartesian km.
            threshold: Strict neighborhood radius in km.

        Returns:
            Two NumPy arrays on the initialized (y, x) grid. The centered
            7 by 7 mean has NaN borders, while raw counts include every pixel.
        """
        tree = cKDTree(np.column_stack((x, y)))
        # query_ball_point includes points at r; move r down one float to retain <.
        radius = np.nextafter(threshold, -np.inf)
        n = tree.query_ball_point(self.points, radius, return_length=True)
        w = n.reshape(self.shape)
        # Counts are finite. NaN padding preserves the centered rolling mean's
        # requirement for a complete 7 x 7 neighborhood, even on tiny grids.
        density = convolve2d(w, np.ones((7, 7)), mode="same", fillvalue=np.nan) / 49
        return density, w.astype(np.int32)


class MetpyImageMaker(ImageMakerBase):
    def _interpolate(self, x: np.ndarray, y: np.ndarray, tec: np.ndarray) -> np.ndarray:
        pts = np.column_stack((x, y))
        return mtpi.interpolate_to_points(pts, tec, self.points, **self.kwargs)


class ScipyRbfImageMaker(ImageMakerBase):
    def _interpolate(self, x: np.ndarray, y: np.ndarray, tec: np.ndarray) -> np.ndarray:
        fin = np.isfinite(tec)
        pts = np.column_stack((x, y))[fin]
        kwargs = dict(self.kwargs)
        if "epsilon" not in kwargs:
            if self.area is None:
                raise RuntimeError(
                    "ScipyRbfImageMaker.area is unset; call initialize() or "
                    "initialize_from_bounds() before __call__, or set "
                    "`epsilon` in the constructor kwargs"
                )
            kwargs["epsilon"] = 1 / np.sqrt(self.area / len(pts))
        rbf = RBFInterpolator(pts, tec[fin], **kwargs)
        return rbf(self.points)


def generate_image(
    data: pd.DataFrame,
    image_maker: ImageMakerBase,
    tec_name: str,
) -> xarray.Dataset:
    """Interpolate a pre-fetched slice onto the image-maker's grid.

    Args:
        data: DataFrame already projected into the image_maker's frame; must
            contain ``x``, ``y``, and ``tec_name`` columns.
        image_maker: Initialized image maker.
        tec_name: Name of the TEC column in ``data``.

    Returns:
        A ``Dataset`` with variables ``image (y, x)`` and ``density (y, x)``.
    """
    return image_maker(data["x"].values, data["y"].values, data[tec_name].values)


def _build_image_for_slice(
    obs: pd.DataFrame,
    rx: pd.DataFrame,
    ts: TimeWindow,
    height: float,
    image_maker: ImageMakerBase,
    tec_name: str,
    lat_limits: tuple[float, float],
    lon_limits: tuple[float, float],
    proj: Local2D,
    ch: WorkerChannel | None = None,
) -> xarray.Dataset | None:
    """Fetch one time window and build its image at the given height.

    Args:
        obs: Observation DataFrame.
        rx: Receiver lookup DataFrame.
        ts: Time window to retrieve.
        height: IPP height in km.
        image_maker: Initialized image maker.
        tec_name: TEC column to interpolate.
        lat_limits: Latitude bounds for retrieval.
        lon_limits: Longitude bounds for retrieval.
        proj: Shared local-cartesian projection.
        ch: Optional worker logging and progress channel.

    Returns:
        Dataset with image and density on (time, y, x), spatial grid coords,
        time equal to ts.start_time, and height(time), or None if retrieval
        failed. Reports one progress tick for each successful or skipped slice.
    """
    with ch or WorkerChannel() as ch:
        ch.info("[%s-%s]: height = %.1f", ts.start_time, ts.end_time, height)
        data = get_data(obs, rx, ts, height, lat_limits, lon_limits, proj=proj)
        if data is None:
            ch.warning("[%s-%s]: FAIL", ts.start_time, ts.end_time)
            ch.report()
            return None
        img = generate_image(data, image_maker, tec_name)
        result = img.expand_dims(time=[ts.start_time]).assign_coords(
            height=("time", [height])
        )
        ch.report()
        return result


def generate_time_stack(
    obs: pd.DataFrame,
    rx: pd.DataFrame,
    image_maker: ImageMakerBase,
    time_windows: list[TimeWindow],
    heights: float | np.ndarray,
    tec_name: str,
    lat_limits: tuple[float, float],
    lon_limits: tuple[float, float],
    proj: Local2D,
    n_jobs: int,
    pbar: bool = False,
) -> xarray.Dataset:
    """Build an image for each time window in parallel.

    Args:
        obs: Observation DataFrame.
        rx: Receiver lookup DataFrame.
        image_maker: Initialized image maker (see
            :meth:`ImageMakerBase.initialize_from_bounds`).
        time_windows: Sequence of time windows produced by
            :func:`gnss_tid.pointdata.make_time_windows`.
        heights: Either a scalar IPP height (km, applied to every window) or
            a 1-D array of length ``len(time_windows)`` giving a per-window
            height.
        tec_name: Name of the TEC variable in the observation data.
        lat_limits: ``(min_lat, max_lat)`` bounds for data retrieval.
        lon_limits: ``(min_lon, max_lon)`` bounds for data retrieval.
        proj: Shared local-cartesian projection; must match the one used to
            initialize ``image_maker``.
        n_jobs: Number of parallel worker processes.
        pbar: Whether to display a tqdm progress bar (default False). Counts
            completed windows, including failed retrievals.

    Returns:
        A ``Dataset`` concatenated along ``time`` with variables ``image``,
        ``density``, and ``height(time)``.  Failed slices are dropped.
    """
    height_arr = np.broadcast_to(np.asarray(heights), (len(time_windows),))
    with (
        worker_channels(
            len(time_windows), desc="Generating image stack", pbar=pbar
        ) as ch,
        Parallel(n_jobs=n_jobs) as parallel,
    ):
        results = parallel(
            delayed(_build_image_for_slice)(
                obs,
                rx,
                ts,
                float(h),
                image_maker,
                tec_name,
                lat_limits,
                lon_limits,
                proj,
                ch,
            )
            for ts, h in zip(time_windows, height_arr, strict=True)
        )
    valid = [r for r in results if r is not None]
    if not valid:
        raise RuntimeError("image generation produced no valid slices")
    return xarray.concat(valid, dim="time")


def generate_image_cube(
    obs: pd.DataFrame,
    rx: pd.DataFrame,
    image_maker: ImageMakerBase,
    time_windows: list[TimeWindow],
    heights: list[float] | np.ndarray,
    tec_name: str,
    lat_limits: tuple[float, float],
    lon_limits: tuple[float, float],
    proj: Local2D,
    n_jobs: int,
    pbar: bool = False,
) -> xarray.Dataset:
    """Build images for every combination of time window and IPP height.

    Args:
        obs: Observation DataFrame.
        rx: Receiver lookup DataFrame.
        image_maker: Image maker initialized with the same projection as ``proj``.
        time_windows: Nonempty list of windows with unique start times.
        heights: Nonempty 1-D sequence of unique, finite IPP heights in km.
        tec_name: Name of the TEC variable in the observation data.
        lat_limits: ``(min_lat, max_lat)`` bounds for data retrieval.
        lon_limits: ``(min_lon, max_lon)`` bounds for data retrieval.
        proj: Shared local-cartesian projection used to initialize ``image_maker``.
        n_jobs: Number of parallel worker processes.
        pbar: Whether to display a tqdm progress bar (default False). Counts
            completed time-height combinations, including failed retrievals.

    Returns:
        Dataset with ``image`` and ``density`` on dimensions
        ``(time, height, y, x)``. Coordinates are window start times, IPP heights
        in km, and the image-maker's spatial grid. Time and height retain their
        input order, including slices whose retrieval failed, filled with NaN.

    Raises:
        ValueError: If either axis is empty or contains duplicates, or heights
            are not a finite 1-D sequence.
        RuntimeError: If data retrieval failed for every combination.
    """
    height_arr = np.asarray(heights, dtype=float)
    if height_arr.ndim != 1 or not height_arr.size or not np.isfinite(height_arr).all():
        raise ValueError("heights must be a nonempty, finite 1-D sequence")
    if np.unique(height_arr).size != height_arr.size:
        raise ValueError("heights must be unique")
    times = np.asarray([ts.start_time for ts in time_windows])
    if not times.size:
        raise ValueError("time_windows must be nonempty")
    if np.unique(times).size != times.size:
        raise ValueError("time_windows must have unique start times")

    with (
        worker_channels(
            len(time_windows) * len(height_arr), desc="Generating image cube", pbar=pbar
        ) as ch,
        Parallel(n_jobs=n_jobs) as parallel,
    ):
        results = parallel(
            delayed(_build_image_for_slice)(
                obs,
                rx,
                ts,
                float(h),
                image_maker,
                tec_name,
                lat_limits,
                lon_limits,
                proj,
                ch,
            )
            for ts in time_windows
            for h in height_arr
        )
    valid = [r for r in results if r is not None]
    if not valid:
        raise RuntimeError("image generation produced no valid slices")

    stack = xarray.concat(valid, dim="time").rename(time="sample")
    return (
        stack.assign_coords(time=("sample", stack["sample"].values))
        .set_index(sample=["time", "height"])
        .unstack("sample")
        .reindex(time=times, height=height_arr)
        .transpose("time", "height", "y", "x")
    )


def generate_height_stack(
    obs: pd.DataFrame,
    rx: pd.DataFrame,
    image_maker: ImageMakerBase,
    time_window: TimeWindow,
    heights: list[float] | np.ndarray,
    tec_name: str,
    lat_limits: tuple[float, float],
    lon_limits: tuple[float, float],
    proj: Local2D,
    n_jobs: int,
    pbar: bool = False,
) -> xarray.Dataset:
    """Build images at a set of IPP heights for one time window.

    Args:
        obs: Observation DataFrame.
        rx: Receiver lookup DataFrame.
        image_maker: Image maker initialized with the same projection as ``proj``.
        time_window: Single time window to retrieve.
        heights: Nonempty 1-D sequence of unique, finite IPP heights in km.
        tec_name: Name of the TEC variable in the observation data.
        lat_limits: ``(min_lat, max_lat)`` bounds for data retrieval.
        lon_limits: ``(min_lon, max_lon)`` bounds for data retrieval.
        proj: Shared local-cartesian projection used to initialize ``image_maker``.
        n_jobs: Number of parallel worker processes.
        pbar: Whether to display a tqdm progress bar (default False).

    Returns:
        Dataset with ``image`` and ``density`` on ``(height, y, x)``, IPP height
        coordinates in input order, spatial grid coordinates, and a scalar
        ``time`` coordinate equal to the window start. Failed retrievals are
        filled with NaN, as in :func:`generate_image_cube`.

    Raises:
        ValueError: If heights are empty, duplicated, nonfinite, or not 1-D.
        RuntimeError: If data retrieval failed at every height.
    """
    return generate_image_cube(
        obs=obs,
        rx=rx,
        image_maker=image_maker,
        time_windows=[time_window],
        heights=heights,
        tec_name=tec_name,
        lat_limits=lat_limits,
        lon_limits=lon_limits,
        proj=proj,
        n_jobs=n_jobs,
        pbar=pbar,
    ).squeeze("time")
