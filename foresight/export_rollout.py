"""Export one completed evaluate_rollout run to dashboard-import.json."""

from functools import partial

from . import export_horizons


MODES = ("autoregressive", "future_reference")
dashboard_rows = partial(export_horizons.dashboard_rows, modes=MODES)
read_results = partial(export_horizons.read_results, modes=MODES)


def main(argv=None):
    return export_horizons.export_dashboard(argv, description=__doc__, modes=MODES)


if __name__ == "__main__":
    main()
