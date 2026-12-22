"""CodeCarbon tracking shared by all scripts."""
import os
from contextlib import contextmanager

from src.paths import EMISSIONS_DIR


@contextmanager
def track_emissions(name):
    """Log energy and emissions of the enclosed block to emissions_results/emissions_<name>.csv.

    The electricity mix is that of the Netherlands; set ECOFAST_COUNTRY (ISO 3166 alpha-3) to change it.
    """
    from codecarbon import OfflineEmissionsTracker

    EMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    tracker = OfflineEmissionsTracker(
        country_iso_code=os.environ.get("ECOFAST_COUNTRY", "NLD"),
        output_dir=str(EMISSIONS_DIR),
        output_file=f"emissions_{name}.csv",
        project_name=name,
        log_level="error",
    )
    tracker.start()
    try:
        yield
    finally:
        emissions = tracker.stop()
        if emissions is not None:
            print(f"Emissions: {emissions:.6f} kg CO2eq")
