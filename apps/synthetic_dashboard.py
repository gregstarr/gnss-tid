"""Run the synthetic dTEC explorer in a browser without Jupyter."""

import argparse
from pathlib import Path

import holoviews as hv
import panel as pn

from gnss_tid.simulate.dashboard import dashboard


def main() -> None:
    """Serve a separate dashboard for each browser session on localhost.

    Reads an optional results path and port from the command line. Returns
    None when the server stops. The input stores are opened read-only.
    """
    sagan = Path("/disk1/tid/users/starr/results")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=sagan if sagan.is_dir() else Path("results"),
        help="Results directory, suite, run or images.zarr store",
    )
    parser.add_argument("--port", type=int, default=5006)
    args = parser.parse_args()
    hv.extension("bokeh")
    pn.serve(
        lambda: dashboard(args.root, cache_trial=True),
        address="127.0.0.1",
        port=args.port,
        title="Synthetic dTEC explorer",
        show=False,
    )


if __name__ == "__main__":
    main()
