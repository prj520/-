from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_PROCESSED = PROJECT_ROOT / "data_processed"
OUTPUTS = PROJECT_ROOT / "outputs"
DOCS = PROJECT_ROOT / "docs"

POWER_SOURCE = DATA_RAW / "power" / "广东_实时电价边界数据_全量(1).csv"
POWER_PROCESSED = DATA_PROCESSED / "power"
GEM_ASSETS = DATA_RAW / "assets" / "gem"
GEOGRAPHY_RAW = DATA_RAW / "geography"
GEOGRAPHY_PROCESSED = DATA_PROCESSED / "geography"
GRID_ENVELOPE = GEOGRAPHY_PROCESSED / "candidate_grid_v0_1_envelope.csv"

ERA5_RAW = DATA_RAW / "weather_era5" / "full"
ERA5_PROCESSED = DATA_PROCESSED / "weather_era5"
ERA5_FEATURES = ERA5_PROCESSED / "features"
ERA5_PILOT_RAW = DATA_RAW / "weather_era5" / "pilot_2026-07"
ECMWF_RAW = DATA_RAW / "weather_nwp" / "ecmwf_ifs"
ECMWF_PROCESSED = DATA_PROCESSED / "weather_nwp" / "ecmwf_ifs"
ECMWF_PILOT_RAW = DATA_RAW / "weather_nwp" / "pilot_2026-07"
PILOT_PROCESSED = DATA_PROCESSED / "pilot_2026-07"

FIGURES = OUTPUTS / "figures"
METRICS = OUTPUTS / "metrics"
SELECTED_SITES = OUTPUTS / "selected_sites"
MODELS = OUTPUTS / "models"
ENERGY_REPORTS = DOCS / "reports" / "energy_structure"
DATA_DICTIONARY = DOCS / "data_dictionary"
