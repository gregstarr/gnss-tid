"""Composable TID synthetic-simulation pipeline.

Implements the analytical-wave scenario core (waves, Gaussian envelopes,
source summation), geometry samplers, and the analytical dTEC forward model.
The mathematical model is independent of observation geometry and imaging
code: a :class:`Scenario` evaluates dTEC (TECU) at arbitrary ``(x, y, t)``
coordinates, samplers produce locations/times only, and forward models
evaluate the physical scene at those coordinates.

Units and conventions
---------------------
- ``x``/``y`` are local Cartesian kilometers in the chosen projection (a
  plain Cartesian km frame for grid controls; a :class:`~gnss_tid.coords.Local2D`
  frame for geographic samplers).
- ``t_seconds`` are relative to the scenario ``reference_time`` epoch.
- dTEC and amplitudes are shell-equivalent TECU evaluated with **no
  elevation-dependent slant mapping**; no ionospheric background or
  detrending is involved in the analytical mode.
- Carrier phase uses ``t`` in seconds; wavelength is in km.
- Direction ``theta`` for planar waves is measured counterclockwise from +x.
"""

from .datasets import (
    _attach_truth,
    apply_gap_mask,
    build_gnss_dataset,
    build_grid_dataset,
)
from .forward import AnalyticalTECForwardModel, ForwardModel
from .geometry import (
    ChunkedGNSSSamples,
    ChunkPolicy,
    GNSSSamples,
    GridSamples,
    PreparedGeometry,
    Sampler,
    assign_master_slots,
    build_master_windows,
    join_receiver_metadata,
    master_epochs,
    prepare_geometry,
)
from .gnss import (
    OrbitGNSSSampler,
    RealGNSSSampler,
    build_rx_metadata_from_ecef,
    ecef_to_geodetic,
    ray_aer,
)
from .noise import NOISE_TILE_SIZE, RNG_VERSION, add_noise, noise_stream
from .physics import (
    CircularWave,
    Envelope,
    GaussianEnvelope,
    PlanarWave,
    RandomFieldEnvelope,
    Scenario,
    Source,
    Wave,
    sample_parameters,
    select_scenario_trials,
)
from .sampling import (
    RANDOM_SPATIAL_RNG_NAMESPACE,
    RANDOM_SPATIAL_RNG_VERSION,
    GridSampler,
    RandomSpatialSampler,
)
from .truth import grid_truth

__all__ = [
    "NOISE_TILE_SIZE",
    "RANDOM_SPATIAL_RNG_NAMESPACE",
    "RANDOM_SPATIAL_RNG_VERSION",
    "RNG_VERSION",
    "AnalyticalTECForwardModel",
    "ChunkPolicy",
    "ChunkedGNSSSamples",
    "CircularWave",
    "Envelope",
    "ForwardModel",
    "GNSSSamples",
    "GaussianEnvelope",
    "GridSampler",
    "GridSamples",
    "OrbitGNSSSampler",
    "PlanarWave",
    "PreparedGeometry",
    "RandomFieldEnvelope",
    "RandomSpatialSampler",
    "RealGNSSSampler",
    "Sampler",
    "Scenario",
    "Source",
    "Wave",
    "_attach_truth",
    "add_noise",
    "apply_gap_mask",
    "assign_master_slots",
    "build_gnss_dataset",
    "build_grid_dataset",
    "build_master_windows",
    "build_rx_metadata_from_ecef",
    "ecef_to_geodetic",
    "grid_truth",
    "join_receiver_metadata",
    "master_epochs",
    "noise_stream",
    "prepare_geometry",
    "ray_aer",
    "sample_parameters",
    "select_scenario_trials",
]
