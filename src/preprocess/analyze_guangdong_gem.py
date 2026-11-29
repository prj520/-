from __future__ import annotations

import json
from pathlib import Path

from src.paths import GEM_ASSETS
import pandas as pd


WIND = GEM_ASSETS / "Global-Wind-Power-Tracker-February-2026.xlsx"
SOLAR = GEM_ASSETS / "Global-Solar-Power-Tracker-February-2026.xlsx"


def clean_city(value: object) -> str:
    if pd.isna(value) or str(value).strip() == "":
        return "未标注城市"
    return str(value).strip()


def summarize(path: Path, sheet: str, technology: str) -> dict:
    df = pd.read_excel(path, sheet_name=sheet)
    gd = df[
        df["State/Province"].astype(str).str.strip().str.casefold().eq("guangdong")
    ].copy()
    gd["City_clean"] = gd["City"].map(clean_city)
    gd["Capacity (MW)"] = pd.to_numeric(gd["Capacity (MW)"], errors="coerce")
    status = (
        gd.groupby("Status", dropna=False)
        .agg(phases=("GEM phase ID", "count"), capacity_mw=("Capacity (MW)", "sum"))
        .reset_index()
        .sort_values("capacity_mw", ascending=False)
    )
    operating = gd[gd["Status"].astype(str).str.casefold().eq("operating")].copy()
    city = (
        operating.groupby("City_clean", dropna=False)
        .agg(
            phases=("GEM phase ID", "count"),
            locations=("GEM location ID", "nunique"),
            capacity_mw=("Capacity (MW)", "sum"),
            missing_coordinates=("Latitude", lambda x: int(x.isna().sum())),
        )
        .reset_index()
        .sort_values("capacity_mw", ascending=False)
    )
    prefecture = (
        operating.assign(
            prefecture=operating["Major area (prefecture, district)"].fillna("未标注地级市")
        )
        .groupby("prefecture", dropna=False)
        .agg(
            phases=("GEM phase ID", "count"),
            locations=("GEM location ID", "nunique"),
            capacity_mw=("Capacity (MW)", "sum"),
        )
        .reset_index()
        .sort_values("capacity_mw", ascending=False)
    )
    coordinate_counts = (
        operating.groupby(["Latitude", "Longitude"], dropna=False)
        .agg(phases=("GEM phase ID", "count"), locations=("GEM location ID", "nunique"))
        .reset_index()
    )
    install = None
    if "Installation Type" in operating.columns:
        install = (
            operating.groupby("Installation Type", dropna=False)
            .agg(phases=("GEM phase ID", "count"), capacity_mw=("Capacity (MW)", "sum"))
            .reset_index()
            .sort_values("capacity_mw", ascending=False)
        )
    return {
        "technology": technology,
        "rows_guangdong_all_statuses": int(len(gd)),
        "capacity_guangdong_all_statuses_mw": float(gd["Capacity (MW)"].sum()),
        "operating_phases": int(len(operating)),
        "operating_locations": int(operating["GEM location ID"].nunique()),
        "operating_capacity_mw": float(operating["Capacity (MW)"].sum()),
        "operating_missing_city": int(operating["City"].isna().sum()),
        "operating_missing_coordinates": int(
            (operating["Latitude"].isna() | operating["Longitude"].isna()).sum()
        ),
        "operating_outside_broad_guangdong_box": int(
            (~operating["Latitude"].between(20.0, 25.6)
             | ~operating["Longitude"].between(109.5, 117.5)).sum()
        ),
        "coordinate_pairs_used_by_multiple_locations": int(
            (coordinate_counts["locations"] > 1).sum()
        ),
        "operating_start_year_min": int(operating["Start year"].dropna().min()),
        "operating_start_year_max": int(operating["Start year"].dropna().max()),
        "status": status.where(pd.notna(status), None).to_dict(orient="records"),
        "city": city.where(pd.notna(city), None).to_dict(orient="records"),
        "prefecture": prefecture.where(pd.notna(prefecture), None).to_dict(orient="records"),
        "installation_type": None
        if install is None
        else install.where(pd.notna(install), None).to_dict(orient="records"),
    }


def main() -> None:
    result = {
        "wind": summarize(WIND, "Data", "wind"),
        "solar": summarize(SOLAR, "Utility-Scale (1 MW+)", "solar"),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
