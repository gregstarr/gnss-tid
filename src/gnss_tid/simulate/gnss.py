"""Recorded and simulated receiver and satellite geometry."""

from __future__ import annotations

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pymap3d

from .geometry import (
    _DEFAULT_CHUNKS,
    ChunkedGNSSSamples,
    ChunkPolicy,
    GNSSSamples,
    _eager_geometry,
    assign_master_slots,
    join_receiver_metadata,
    master_epochs,
    prepare_geometry,
)
from .physics import _validate_positive


def _unmatched_count(frame, epochs, tolerance):
    """Count source rows outside the schedule tolerance.

    Args:
        frame: Concrete source observation partition containing time.
        epochs: Eager master datetime schedule.
        tolerance: Maximum nearest-slot distance in seconds.

    Returns:
        One-element int64 pandas Series, suitable for a lazy sum reduction.
    """
    _, matched = assign_master_slots(
        pd.to_datetime(frame["time"]).to_numpy(), epochs, tolerance
    )
    return pd.Series([int((~matched).sum())], dtype="int64")


def _real_geometry_partition(
    frame,
    rx,
    epochs,
    reference_time,
    proj,
    height,
    el_min,
    availability,
    tec_column,
    tolerance,
):
    """Filter and project one concrete observation partition with shared science.

    Args:
        frame: Pandas source rows carrying stable obs_id/time/rx/sv/az/el.
        rx: Globally validated small receiver lookup, geodetic degrees/km.
        epochs: Master datetime schedule.
        reference_time: Scenario epoch for seconds offsets.
        proj: Shared Local2D frame.
        height: Physical shell altitude in km.
        el_min: Elevation threshold in degrees.
        availability: Geometry or observed availability policy.
        tec_column: Finite measurement column for observed availability.
        tolerance: Nearest-slot timestamp tolerance in seconds.

    Returns:
        Pandas projected rows preserving actual time, source obs_id and
        authoritative master_slot, with local x/y in km and t_seconds.
    """
    from ..pointdata import convert_to_local_coords, project_to_ipp

    slots, matched = assign_master_slots(
        pd.to_datetime(frame["time"]).to_numpy(), epochs, tolerance
    )
    valid = matched & (frame["el"].to_numpy() >= el_min)
    valid &= np.isfinite(frame["az"]) & np.isfinite(frame["el"])
    if availability == "observed":
        valid &= np.isfinite(frame[tec_column])
    result = frame.loc[valid].assign(master_slot=slots[valid]).reset_index(drop=True)
    result = join_receiver_metadata(result, rx)
    if len(result):
        result = project_to_ipp(result, result[["lat", "lon", "alt"]].to_numpy(), height)
        result = convert_to_local_coords(result, proj)
    else:
        result = result.assign(x=pd.Series(dtype="float64"), y=pd.Series(dtype="float64"))
    result["t_seconds"] = (
        pd.to_datetime(result["time"]) - pd.Timestamp(reference_time)
    ).dt.total_seconds()
    return result


class RealGNSSSampler:
    """Epoch-level GNSS sampler from loaded real observations.

    Works from the original epoch-level observations, before
    ``pointdata.get_data()``'s receiver/satellite window aggregation. Every
    retained geometry row receives a simulated measurement (geometry-only
    availability by default); an opt-in observed-availability mode excludes
    rows where a selected loaded TEC column is nonfinite.

    Attributes:
        obs: Epoch-level observation DataFrame from
            ``pointdata.load_observations()``.
        rx: Receiver metadata DataFrame (unique by receiver identity).
        proj: Shared :class:`~gnss_tid.coords.Local2D` projection frame.
        true_height_km: True thin-shell height in km for IPP projection.
        el_min: Minimum elevation filter in degrees.
        start_time: Requested schedule start (UTC, timezone-naive).
        end_time: Requested schedule end, aligned to the cadence.
        cadence_s: Positive raw sampling cadence in seconds.
        availability: ``"geometry"`` or ``"observed"`` availability policy.
        tec_column: Selected TEC column for observed availability.
        timestamp_tolerance_s: Optional nearest-slot tolerance in seconds.
    """

    def __init__(
        self,
        obs: pd.DataFrame | dd.DataFrame,
        rx: pd.DataFrame,
        proj,
        true_height_km: float,
        start_time,
        end_time,
        cadence_s: float,
        el_min: float = 0.0,
        availability: str = "geometry",
        tec_column: str | None = None,
        timestamp_tolerance_s: float = 0.0,
    ) -> None:
        """Store observation tables and sampling settings.

        Args:
            obs: Epoch-level pandas or Dask observation DataFrame with ``time``, ``rx``,
                ``sv``, ``az``, ``el`` columns (from
                ``pointdata.load_observations()``). Missing pandas obs_id is
                assigned once before filtering. Dask inputs require stable,
                non-null globally unique obs_id, validated at preparation.
            rx: Receiver metadata with ``rx``, ``lat``, ``lon``, ``alt``.
            proj: Shared :class:`~gnss_tid.coords.Local2D` projection.
            true_height_km: True thin-shell height in km.
            start_time: Requested schedule start (both endpoints included).
            end_time: Requested schedule end, cadence-aligned.
            cadence_s: Positive raw sampling cadence in seconds.
            el_min: Minimum elevation filter in degrees.
            availability: ``"geometry"`` gives every retained geometry row a
                simulated measurement; ``"observed"`` additionally excludes
                rows where ``tec_column`` is nonfinite after loader
                filtering.
            tec_column: Selected TEC column for observed availability
                (required when ``availability == "observed"``).
            timestamp_tolerance_s: Optional nearest-slot tolerance in
                seconds; must be less than half the raw cadence.

        Raises:
            ValueError: If required columns are missing, availability
                settings are inconsistent, or the cadence is not positive.
        """
        for col in ("time", "rx", "sv", "az", "el"):
            if col not in obs.columns:
                raise ValueError(f"obs is missing required column '{col}'")
        if availability not in ("geometry", "observed"):
            raise ValueError("availability must be 'geometry' or 'observed'")
        if availability == "observed" and not tec_column:
            raise ValueError("observed availability requires a tec_column")
        if availability == "observed" and tec_column not in obs.columns:
            raise ValueError(f"tec_column '{tec_column}' not in obs")
        _validate_positive(cadence_s, "cadence_s")
        self.obs = (
            obs.reset_index(drop=True).copy() if isinstance(obs, pd.DataFrame) else obs
        )
        if "obs_id" not in self.obs.columns:
            if not isinstance(self.obs, pd.DataFrame):
                raise ValueError("Dask observations require explicit stable obs_id")
            self.obs["obs_id"] = np.arange(len(self.obs), dtype="int64")
        if isinstance(self.obs, pd.DataFrame) and (
            self.obs["obs_id"].isna().any() or not self.obs["obs_id"].is_unique
        ):
            raise ValueError("obs_id must be non-null and globally unique")
        self.rx = rx.copy()
        self.proj = proj
        self.true_height_km = float(true_height_km)
        self.el_min = float(el_min)
        self.start_time = pd.Timestamp(start_time).to_datetime64()
        self.end_time = pd.Timestamp(end_time).to_datetime64()
        self.cadence_s = float(cadence_s)
        self.availability = str(availability)
        self.tec_column = tec_column
        self.timestamp_tolerance_s = float(timestamp_tolerance_s)
        self.unmatched_rows = 0

    def sample_chunked(
        self, reference_time: np.datetime64, chunks: ChunkPolicy = _DEFAULT_CHUNKS
    ) -> ChunkedGNSSSamples:
        """Partition, filter and project real geometry without computing payloads.

        Args:
            reference_time: Scenario epoch for actual-timestamp seconds.
            chunks: Geometry partition and aligned observation chunk policy.

        Returns:
            ChunkedGNSSSamples retaining source IDs and nearest master_slot.
            Dask source IDs must already be stable and globally unique; their
            global validation executes at prepare_geometry, before filtering.
        """
        epochs = master_epochs(self.start_time, self.end_time, self.cadence_s)
        assign_master_slots(
            np.array([], dtype="datetime64[ns]"), epochs, self.timestamp_tolerance_s
        )
        # The complete small lookup must be checked before partitioned joins.
        join_receiver_metadata(
            pd.DataFrame({"rx": pd.Series(dtype=self.rx["rx"].dtype)}), self.rx
        )
        rx = self.rx.drop_duplicates("rx").reset_index(drop=True)
        source = (
            dd.from_pandas(self.obs, chunksize=chunks.obs, sort=False)
            if isinstance(self.obs, pd.DataFrame)
            else self.obs
        )
        meta = source._meta.copy()
        meta["master_slot"] = pd.Series(dtype="int64")
        for name in rx.columns:
            if name not in meta:
                meta[name] = pd.Series(dtype=rx[name].dtype)
        for name in ("x", "y", "t_seconds"):
            meta[name] = pd.Series(dtype="float64")
        obs = source.map_partitions(
            _real_geometry_partition,
            rx,
            epochs,
            np.datetime64(reference_time),
            self.proj,
            self.true_height_km,
            self.el_min,
            self.availability,
            self.tec_column,
            self.timestamp_tolerance_s,
            meta=meta,
        )
        unmatched = source.map_partitions(
            _unmatched_count,
            epochs,
            self.timestamp_tolerance_s,
            meta=pd.Series(dtype="int64"),
        ).sum()
        return ChunkedGNSSSamples(
            obs,
            epochs,
            rx,
            self.proj,
            self.true_height_km,
            source_ids=source["obs_id"],
            unmatched=unmatched,
            chunks=chunks,
        )

    def sample(self, reference_time: np.datetime64) -> GNSSSamples:
        """Build epoch-level GNSS sample geometry.

        Assigns observations to master slots, applies elevation and
        availability filtering, projects retained rows to IPPs with
        ``pointdata.project_to_ipp()`` and
        ``pointdata.convert_to_local_coords()``, and computes ``t_seconds``
        from each retained row's actual timestamp relative to the scenario
        epoch.

        Args:
            reference_time: Scenario epoch; ``t_seconds`` are relative to it.

        Returns:
            :class:`GNSSSamples` with one row per retained original
            observation: ``obs_id``, ``time``, ``rx``, ``sv``, ``az``,
            ``el``, ``x`` (km), ``y`` (km), ``t_seconds``, and receiver
            metadata. Evaluating the analytical field yields one dTEC value
            per retained observation.

        Raises:
            ValueError: If the timestamp tolerance exceeds half the cadence.
        """
        if not isinstance(self.obs, pd.DataFrame):
            prepared = prepare_geometry(self.sample_chunked(reference_time))
            self.unmatched_rows = prepared.unmatched_rows
            try:
                return GNSSSamples(
                    prepared.obs.compute(),
                    self.rx,
                    self.proj,
                    self.true_height_km,
                    prepared.epochs,
                )
            finally:
                prepared.release()
        epochs = master_epochs(self.start_time, self.end_time, self.cadence_s)
        self.unmatched_rows = int(
            _unmatched_count(self.obs, epochs, self.timestamp_tolerance_s).iloc[0]
        )
        obs = _real_geometry_partition(
            self.obs,
            self.rx,
            epochs,
            np.datetime64(reference_time),
            self.proj,
            self.true_height_km,
            self.el_min,
            self.availability,
            self.tec_column,
            self.timestamp_tolerance_s,
        )
        return GNSSSamples(
            obs=obs,
            rx=self.rx.drop_duplicates(subset=["rx"]).reset_index(drop=True),
            proj=self.proj,
            true_height_km=self.true_height_km,
            schedule=epochs,
        )


# ---------------------------------------------------------------------------
# OrbitGNSSSampler
# ---------------------------------------------------------------------------


def ecef_to_geodetic(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert ECEF coordinates (km) to geodetic latitude/longitude/altitude.

    Uses ``pymap3d.ecef2geodetic`` (validated round trips) rather than the
    legacy spherical conversion, which returns spherical latitude and
    radius-derived altitude and treats them as geodetic.

    Args:
        x: ECEF x in km (scalar or array).
        y: ECEF y in km.
        z: ECEF z in km.

    Returns:
        Tuple ``(lat, lon, alt_km)`` of geodetic coordinates in degrees and
        kilometers.

    Raises:
        ValueError: If the round trip fails beyond tolerance.
    """
    lat, lon, alt_m = pymap3d.ecef2geodetic(
        np.asarray(x, dtype=float) * 1000.0,
        np.asarray(y, dtype=float) * 1000.0,
        np.asarray(z, dtype=float) * 1000.0,
    )
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    alt_km = np.asarray(alt_m, dtype=float) / 1000.0
    # validate the ECEF-to-geodetic round trip
    check_x, check_y, check_z = pymap3d.geodetic2ecef(lat, lon, alt_m)
    err = np.max(
        np.abs(
            np.stack(
                [
                    np.asarray(check_x) - np.asarray(x, dtype=float) * 1000.0,
                    np.asarray(check_y) - np.asarray(y, dtype=float) * 1000.0,
                    np.asarray(check_z) - np.asarray(z, dtype=float) * 1000.0,
                ]
            )
        )
    )
    if err > 1e-3:  # sub-millimeter tolerance for the float64 round trip
        raise ValueError(f"ECEF-to-geodetic round trip failed: max error {err} m")
    return lat, lon, alt_km


def build_rx_metadata_from_ecef(
    receivers: np.ndarray,
    rx_names: list[str] | None = None,
) -> pd.DataFrame:
    """Derive canonical geodetic receiver metadata from ECEF coordinates.

    Args:
        receivers: Shape ``(N, 3)`` ECEF coordinates of receivers in km.
        rx_names: Optional receiver names; defaults to ``rx0..rxN-1``.

    Returns:
        Receiver metadata DataFrame with one record per ``rx``: geodetic
        ``lat``/``lon`` (degrees), ellipsoidal ``alt`` normalized to km,
        and ECEF coordinates ``x_ecef``/``y_ecef``/``z_ecef`` in km.

    Raises:
        ValueError: If the ECEF-to-geodetic round trip fails or receivers
            are empty/nonfinite.
    """
    receivers = np.asarray(receivers, dtype=float)
    if receivers.ndim != 2 or receivers.shape[1] != 3 or not len(receivers):
        raise ValueError("receivers must be a nonempty (N, 3) ECEF array in km")
    if not np.all(np.isfinite(receivers)):
        raise ValueError("receivers must be finite ECEF coordinates in km")
    if rx_names is None:
        rx_names = [f"rx{i}" for i in range(len(receivers))]
    if len(rx_names) != len(receivers):
        raise ValueError("rx_names length must match the receiver count")
    lat, lon, alt_km = ecef_to_geodetic(receivers[:, 0], receivers[:, 1], receivers[:, 2])
    return pd.DataFrame(
        {
            "rx": rx_names,
            "lat": lat,
            "lon": lon,
            "alt": alt_km,
            "x_ecef": receivers[:, 0],
            "y_ecef": receivers[:, 1],
            "z_ecef": receivers[:, 2],
        }
    )


def ray_aer(
    receivers: np.ndarray,
    satellites: np.ndarray,
    rx_metadata: pd.DataFrame,
    receiver_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute azimuth/elevation from receiver-to-satellite rays.

    Uses the canonical geodetic receiver metadata (derived from the exact
    ECEF coordinates) as the observer so the rays and metadata agree.

    Args:
        receivers: Shape ``(N, 3)`` receiver ECEF coordinates in km.
        satellites: Shape ``(N, 3)`` satellite ECEF coordinates in km.
        rx_metadata: Canonical receiver metadata from
            :func:`build_rx_metadata_from_ecef` (one record per receiver).
        receiver_indices: Explicit metadata row per ray. If absent, infer
            the historical receiver-major layout for one epoch only.

    Returns:
        Tuple ``(az, el)`` of azimuth/elevation in degrees.

    Raises:
        ValueError: If ray agreement checks fail.
    """
    receivers = np.asarray(receivers, dtype=float)
    satellites = np.asarray(satellites, dtype=float)
    if receivers.shape != satellites.shape:
        raise ValueError("receivers and satellites must have matching shapes")
    if not np.all(np.isfinite(receivers)) or not np.all(np.isfinite(satellites)):
        raise ValueError("receivers and satellites must be finite ECEF coordinates")
    # Preserve the historical single-epoch receiver-major inference for callers
    # that do not provide explicit receiver ordinals.
    n_rx = len(rx_metadata)
    indices = (
        np.repeat(np.arange(n_rx), len(receivers) // n_rx)
        if receiver_indices is None
        else np.asarray(receiver_indices)
    )
    if len(indices) != len(receivers):
        raise ValueError(
            "receiver count mismatch: metadata has "
            f"{n_rx} records but {len(receivers)} rows were given"
        )
    lats = rx_metadata["lat"].to_numpy(dtype=float)[indices]
    lons = rx_metadata["lon"].to_numpy(dtype=float)[indices]
    alts = rx_metadata["alt"].to_numpy(dtype=float)[indices] * 1000.0
    az, el, _ = pymap3d.ecef2aer(*(satellites * 1000.0).T, lats, lons, alts)
    check = pymap3d.aer2ecef(az, el, 1000.0, lats, lons, alts)
    point = np.stack(check, axis=-1) / 1000.0
    direction = satellites - receivers
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    if not np.all(np.isfinite(point)):
        raise ValueError("ray agreement check produced nonfinite coordinates")
    off_ray = np.linalg.norm(np.cross(point - receivers, direction), axis=-1)
    if np.any(off_ray > 1e-6):
        raise ValueError(
            f"ray agreement check failed: maximum off-ray distance {off_ray.max()} km"
        )
    return az, el


def _orbit_geometry_meta(rx: pd.DataFrame) -> pd.DataFrame:
    """Build explicit metadata without probing any orbit geometry kernel.

    Args:
        rx: Eager canonical geodetic/ECEF receiver metadata.

    Returns:
        Empty typed pandas table containing ray, slot, pair-ordinal and
        projected coordinate columns in worker-kernel output order.
    """
    meta = pd.DataFrame(
        {
            name: pd.Series(dtype=dtype)
            for name, dtype in {
                "time": "datetime64[ns]",
                "rx": "str",
                "sv": "str",
                "az": "float64",
                "el": "float64",
                "t_seconds": "float64",
                "obs_id": "int64",
                "master_slot": "int64",
                "rx_ordinal": "int64",
                "sv_ordinal": "int64",
            }.items()
        }
    )
    for name in rx:
        if name not in meta:
            meta[name] = pd.Series(dtype=rx[name].dtype)
    meta["x"] = pd.Series(dtype="float64")
    meta["y"] = pd.Series(dtype="float64")
    return meta


def _orbit_geometry_group(
    receivers,
    static_satellites,
    satellite_fn,
    rx,
    epochs,
    start,
    reference_time,
    el_min,
    proj,
):
    """Evaluate one concrete orbit epoch group with existing IPP science.

    Args:
        receivers: Fixed receiver ECEF km array, shape (receiver, 3).
        static_satellites: Optional fixed satellite ECEF km coordinates.
        satellite_fn: Otherwise callable orbital elements evaluated in seconds.
        rx: Canonical receiver metadata, geodetic degrees/km.
        epochs: Absolute datetime epochs assigned to this group.
        start: First global master slot.
        reference_time: Scenario epoch for offsets and orbital phase.
        el_min: Elevation filter in degrees.
        proj: Local2D projection frame.

    Returns:
        Pandas projected geometry, with explicit empty output when no ray
        survives, and numeric receiver/satellite ordinals for canonical order.
    """
    from ..pointdata import convert_to_local_coords, project_to_ipp

    frames = []
    for slot, epoch in enumerate(epochs, start):
        seconds = float((epoch - reference_time) / np.timedelta64(1, "s"))
        satellites = static_satellites if satellite_fn is None else satellite_fn(seconds)
        ri = np.repeat(np.arange(len(receivers)), len(satellites))
        si = np.tile(np.arange(len(satellites)), len(receivers))
        az, el = ray_aer(receivers[ri], satellites[si], rx, ri)
        valid = (el >= el_min) & np.isfinite(az) & np.isfinite(el)
        if not valid.any():
            continue
        frames.append(
            pd.DataFrame(
                {
                    "time": np.full(valid.sum(), np.datetime64(epoch, "ns")),
                    "rx": rx["rx"].to_numpy()[ri[valid]],
                    "sv": np.array([f"SV{j}" for j in range(len(satellites))])[si[valid]],
                    "az": az[valid],
                    "el": el[valid],
                    "t_seconds": np.full(valid.sum(), seconds),
                    "obs_id": (ri * len(satellites) + si)[valid],
                    "master_slot": np.full(valid.sum(), slot, dtype="int64"),
                    "rx_ordinal": ri[valid],
                    "sv_ordinal": si[valid],
                }
            )
        )
    if not frames:
        return _orbit_geometry_meta(rx)
    obs = join_receiver_metadata(pd.concat(frames, ignore_index=True), rx)
    obs = project_to_ipp(obs, obs[["lat", "lon", "alt"]].to_numpy(), 350.0)
    return convert_to_local_coords(obs, proj)


class OrbitGNSSSampler:
    """Geometry-only GNSS sampler from simulated orbit geometry.

    Reuses orbit and receiver-distribution utilities in
    :mod:`gnss_tid.simulation` to produce geometry-only GNSS rows in the
    same shape as :class:`RealGNSSSampler`. Receiver metadata is derived
    from the exact ECEF coordinates with validated ECEF-to-geodetic round
    trips; azimuth/elevation are computed from that same observer. Random
    geometry generation is reproducible from a seed.

    Attributes:
        n_rx: Number of receivers.
        n_sat: Number of satellites.
        lat_range: Receiver latitude range in degrees.
        lon_range: Receiver longitude range in degrees.
        el_min: Minimum elevation filter in degrees.
        seed: Geometry-generation seed (separate from parameter and noise
            streams).
    """

    def __init__(
        self,
        n_rx: int = 20,
        n_sat: int = 8,
        lat_range: tuple[float, float] = (35.0, 45.0),
        lon_range: tuple[float, float] = (-110.0, -100.0),
        el_min: float = 15.0,
        seed: int = 0,
        receivers: np.ndarray | None = None,
        satellites: np.ndarray | None = None,
        start_time=None,
        end_time=None,
        cadence_s: float = 60.0,
    ) -> None:
        """Configure the orbit sampler geometry.

        Args:
            n_rx: Number of random receivers (ignored when ``receivers`` is
                supplied).
            n_sat: Number of satellites at typical GPS orbital altitude
                (ignored when ``satellites`` is supplied).
            lat_range: Receiver latitude range in degrees.
            lon_range: Receiver longitude range in degrees.
            el_min: Minimum elevation filter in degrees.
            seed: Geometry-generation seed for reproducibility.
            receivers: Optional explicit ``(N, 3)`` receiver ECEF array in
                km; deterministic geometry without random generation.
            satellites: Optional explicit ``(N, 3)`` satellite ECEF array in
                km; static geometry without orbital motion.
            start_time: Requested schedule start; both endpoints included.
            end_time: Requested schedule end, cadence-aligned.
            cadence_s: Positive raw sampling cadence in seconds.
        """
        _validate_positive(cadence_s, "cadence_s")
        if (start_time is None) != (end_time is None):
            raise ValueError("start_time and end_time must be supplied together")
        self.n_rx = int(n_rx)
        self.n_sat = int(n_sat)
        self.lat_range = tuple(lat_range)
        self.lon_range = tuple(lon_range)
        self.el_min = float(el_min)
        self.seed = int(seed)
        self.cadence_s = float(cadence_s)
        self.start_time = start_time
        self.end_time = end_time
        self._receivers = (
            None if receivers is None else np.asarray(receivers, dtype=float)
        )
        self._satellites = (
            None if satellites is None else np.asarray(satellites, dtype=float)
        )
        self._diagnostic_path = None

    def set_diagnostic_path(self, path: str | None) -> None:
        """Set optional path for writing diagnostic output files.

        When set, the sampler will write two CSV files after each ``sample()``
        call:
        - ``<path>_receivers.csv``: Receiver ECEF/geodetic positions
        - ``<path>_ipps.csv``: Ionospheric Piercing Point positions at each
          time step

        Args:
            path: Base file path stem; e.g. ``"diagnostics"`` writes to
                ``diagnostics_receivers.csv`` and ``diagnostics_ipps.csv``.
            Set to ``None`` (default) to disable diagnostic output.

        The chunked API never writes diagnostics. Applications explicitly call
        PreparedGeometry.export_diagnostics after preparing geometry instead.
        """
        self._diagnostic_path = path

    def sample(self, reference_time: np.datetime64, proj) -> GNSSSamples:
        """Build geometry-only GNSS sample geometry over the requested time axis.

        Generates (or takes preconfigured) receiver ECEF coordinates and
        satellite positions at each requested epoch (deterministic orbital
        motion from fixed elements when ``satellites`` is not supplied),
        derives canonical geodetic receiver metadata from those exact
        coordinates, computes azimuth/elevation from that same observer,
        filters below-elevation rays, and projects retained rays to IPPs
        with the same helpers as :class:`RealGNSSSampler`.

        Args:
            reference_time: Scenario epoch (UTC, timezone-naive);
                ``t_seconds`` are relative to it.
            proj: Shared :class:`~gnss_tid.coords.Local2D` projection.

        Returns:
            :class:`GNSSSamples` with geometry-only rows in the same shape
            as :class:`RealGNSSSampler` output: ``obs_id``, ``time``, ``rx``,
            ``sv``, ``az``, ``el``, ``x`` (km), ``y`` (km), ``t_seconds``,
            and receiver metadata.

        Raises:
            ValueError: If geometry generation or ray validation fails.
        """
        result = _eager_geometry(self.sample_chunked(reference_time, proj))
        if self._diagnostic_path is not None:
            receivers = result.rx[["x_ecef", "y_ecef", "z_ecef"]].to_numpy()
            self._write_diagnostics(
                receivers,
                result.obs,
                result.obs["t_seconds"].unique(),
                self._diagnostic_path,
            )
        return result

    def sample_chunked(
        self,
        reference_time: np.datetime64,
        proj,
        chunks: ChunkPolicy = _DEFAULT_CHUNKS,
    ) -> ChunkedGNSSSamples:
        """Build independent lazy orbit epoch groups sharing fixed elements.

        Args:
            reference_time: Scenario epoch for orbital offsets and t_seconds.
            proj: Local2D projection frame (does not change the 350 km shell).
            chunks: Positive epoch-group and aligned observation chunk sizes.

        Returns:
            ChunkedGNSSSamples with numeric rx_ordinal/sv_ordinal retaining
            receiver-major order in each epoch. Ray conversion is vectorized
            inside epochs. No geometry tasks or diagnostic sinks run here.
        """
        reference_time = np.datetime64(reference_time)
        rng = np.random.default_rng(self.seed)
        receivers = (
            self._receivers
            if self._receivers is not None
            else self._generate_receivers(rng)
        )
        satellite_fn = (
            None if self._satellites is not None else self._satellite_motion(rng)
        )
        rx = build_rx_metadata_from_ecef(receivers)
        epochs = (
            np.array([reference_time])
            if self.start_time is None
            else master_epochs(self.start_time, self.end_time, self.cadence_s)
        )
        meta = _orbit_geometry_meta(rx)
        tasks = [
            dask.delayed(_orbit_geometry_group)(
                receivers,
                self._satellites,
                satellite_fn,
                rx,
                epochs[start : start + chunks.geometry_epochs],
                start,
                reference_time,
                self.el_min,
                proj,
            )
            for start in range(0, len(epochs), chunks.geometry_epochs)
        ]
        return ChunkedGNSSSamples(
            dd.from_delayed(tasks, meta=meta),
            epochs,
            rx,
            proj,
            350.0,
            generated_ids=True,
            ordered=True,
            chunks=chunks,
        )

    def _write_diagnostics(
        self,
        receivers: np.ndarray,
        obs: pd.DataFrame,
        t_offsets: np.ndarray,
        path: str,
    ) -> None:
        """Write diagnostic CSV files for orbit geometry.

        Creates two files:
        - ``{path}_receivers.csv``: Receiver ECEF/geodetic positions (one row
          per receiver, with ECEF and geodetic coords).
        - ``{path}_ipps.csv``: IPP positions at each time step (one row per
          observation with IPP lat/lon, receiver, satellite, and t_seconds).

        Args:
            receivers: Shape ``(N, 3)`` receiver ECEF coordinates in km.
            obs: DataFrame with observation rows after IPP projection and
                local coordinate conversion.
            t_offsets: Array of time offsets (seconds) for each epoch.
            path: Base file path stem for the diagnostic files.
        """
        import os

        # Ensure output directory exists
        diag_dir = os.path.dirname(path)
        if diag_dir:
            os.makedirs(diag_dir, exist_ok=True)

        # --- Receivers diagnostic ---
        rx_lats, rx_lons, rx_alts = ecef_to_geodetic(
            receivers[:, 0], receivers[:, 1], receivers[:, 2]
        )
        receivers_df = pd.DataFrame(
            {
                "rx": [f"rx{i}" for i in range(len(receivers))],
                "lat_deg": rx_lats,
                "lon_deg": rx_lons,
                "alt_km": rx_alts,
                "x_ecef_km": receivers[:, 0],
                "y_ecef_km": receivers[:, 1],
                "z_ecef_km": receivers[:, 2],
            }
        )
        receivers_path = f"{path}_receivers.csv"
        receivers_df.to_csv(receivers_path, index=False)
        # LOGGER.info("wrote receiver diagnostics to %s", receivers_path)

        # --- IPPs diagnostic ---
        # Group observations by time step (t_seconds) and extract IPP lat/lon
        ipp_rows = []
        for _t_idx, t_sec in enumerate(t_offsets):
            t_obs = obs[obs["t_seconds"] == float(t_sec)]
            for _, row in t_obs.iterrows():
                ipp_rows.append(
                    {
                        "time_step": int(t_sec),
                        "obs_id": int(row["obs_id"]),
                        "rx": str(row["rx"]),
                        "sv": str(row["sv"]),
                        "ipp_lat_deg": float(row["lat"]),
                        "ipp_lon_deg": float(row["lon"]),
                        "alt_km": float(row["alt"]),
                        "x_km": float(row["x"]),
                        "y_km": float(row["y"]),
                        "t_seconds": float(row["t_seconds"]),
                    }
                )
        ipps_df = pd.DataFrame(ipp_rows)
        ipps_path = f"{path}_ipps.csv"
        ipps_df.to_csv(ipps_path, index=False)
        # LOGGER.info("wrote IPP diagnostics to %s", ipps_path)

    def _satellite_motion(self, rng: np.random.Generator):
        """Build a deterministic satellite motion function from fixed elements.

        A GPS satellite makes two inertial revolutions per sidereal day
        (about 11 h 58 min per orbit). Rotate the orbital nodes westward
        to express the positions in the Earth-fixed receiver frame.

        Args:
            rng: Geometry random generator.

        Returns:
            Callable ``f(t_seconds) -> (N, 3)`` satellite ECEF coordinates
            in km.
        """
        radius = 26560.0
        inclination = np.radians(55.0)
        earth_rate = 2 * np.pi / 86164.0905  # radians per second
        omega = 2 * earth_rate
        phases = rng.uniform(0, 2 * np.pi, self.n_sat)
        nodes = rng.uniform(0, 2 * np.pi, self.n_sat)
        cos_i, sin_i = np.cos(inclination), np.sin(inclination)

        def position(t_seconds: float) -> np.ndarray:
            """Return satellite ECEF positions at a time offset.

            Args:
                t_seconds: Time in seconds relative to the scenario epoch.

            Returns:
                Shape ``(N, 3)`` satellite ECEF coordinates in km.
            """
            angle = phases + omega * t_seconds
            longitude = nodes - earth_rate * t_seconds
            c, s = np.cos(longitude), np.sin(longitude)
            x_orb = radius * np.cos(angle)
            y_orb = radius * np.sin(angle) * cos_i
            z_orb = radius * np.sin(angle) * sin_i
            return np.column_stack((x_orb * c - y_orb * s, x_orb * s + y_orb * c, z_orb))

        return position

    def _generate_receivers(self, rng: np.random.Generator) -> np.ndarray:
        """Generate random receiver locations uniform over the range.

        Args:
            rng: Geometry random generator.

        Returns:
            Shape ``(N, 3)`` receiver ECEF coordinates in km.
        """
        lons = rng.uniform(self.lon_range[0], self.lon_range[1], self.n_rx)
        sin_lats = rng.uniform(
            np.sin(np.radians(self.lat_range[0])),
            np.sin(np.radians(self.lat_range[1])),
            self.n_rx,
        )
        lats = np.degrees(np.arcsin(sin_lats))
        from ..coords import spherical2ecef

        return spherical2ecef(lats, lons, np.full(self.n_rx, 6378.137))
