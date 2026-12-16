"""Export one completed evaluate_direct run to dashboard-import.json."""

from .export_horizons import export_dashboard


def main(argv=None):
    return export_dashboard(argv, description=__doc__, modes=("direct",))


if __name__ == "__main__":
    main()
