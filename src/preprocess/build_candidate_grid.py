from __future__ import annotations

from pathlib import Path

from src.paths import FIGURES, GEM_ASSETS, GEOGRAPHY_PROCESSED
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


OUTPUT = GEOGRAPHY_PROCESSED
WIND = GEM_ASSETS / "Global-Wind-Power-Tracker-February-2026.xlsx"
SOLAR = GEM_ASSETS / "Global-Solar-Power-Tracker-February-2026.xlsx"
LAT_MIN, LAT_MAX = 20.0, 26.0
LON_MIN, LON_MAX = 109.0, 118.0
STEP = 0.25


def load_assets(path: Path, sheet: str) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name=sheet)
    province = frame["State/Province"].astype(str).str.strip().str.casefold()
    status = frame["Status"].astype(str).str.strip().str.casefold()
    frame = frame.loc[province.eq("guangdong") & status.eq("operating")].copy()
    for column in ["Latitude", "Longitude", "Start year", "Capacity (MW)"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.loc[frame["Start year"].le(2025)]
    frame = frame.loc[
        frame["Latitude"].between(-90, 90)
        & frame["Longitude"].between(-180, 180)
    ]
    return frame


def nearest_distance_km(points: np.ndarray, assets: np.ndarray) -> np.ndarray:
    lat1 = np.radians(points[:, 0])[:, None]
    lon1 = np.radians(points[:, 1])[:, None]
    lat2 = np.radians(assets[:, 0])[None, :]
    lon2 = np.radians(assets[:, 1])[None, :]
    a = np.sin((lat2 - lat1) / 2) ** 2
    a += np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a.min(axis=1), 0, 1)))


def make_grid(wind: pd.DataFrame, solar: pd.DataFrame) -> pd.DataFrame:
    latitudes = np.round(np.arange(LAT_MIN, LAT_MAX + STEP / 2, STEP), 2)
    longitudes = np.round(np.arange(LON_MIN, LON_MAX + STEP / 2, STEP), 2)
    grid = pd.DataFrame(
        [(lat, lon) for lat in latitudes[::-1] for lon in longitudes],
        columns=["latitude", "longitude"],
    )
    grid.insert(0, "grid_id", [f"G{i:04d}" for i in range(1, len(grid) + 1)])
    points = grid[["latitude", "longitude"]].to_numpy()
    for kind, assets in [("wind", wind), ("solar", solar)]:
        grid[f"nearest_{kind}_2025_project_km"] = nearest_distance_km(
            points, assets[["Latitude", "Longitude"]].to_numpy()
        ).round(2)
    return grid


def draw_map(grid: pd.DataFrame, wind: pd.DataFrame, solar: pd.DataFrame) -> None:
    image = Image.new("RGB", (1400, 1060), "#ffffff")
    draw = ImageDraw.Draw(image)
    font_path = r"C:/Windows/Fonts/msyh.ttc"
    title = ImageFont.truetype(font_path, 34)
    body = ImageFont.truetype(font_path, 20)
    small = ImageFont.truetype(font_path, 17)
    left, right, top, bottom = 95, 1305, 170, 930

    def xy(lat: float, lon: float) -> tuple[float, float]:
        x = left + (lon - LON_MIN) / (LON_MAX - LON_MIN) * (right - left)
        y = top + (LAT_MAX - lat) / (LAT_MAX - LAT_MIN) * (bottom - top)
        return x, y

    draw.text((95, 35), "广东气象候选网格外框 v0.1", font=title, fill="#172f43")
    draw.text(
        (95, 93), "0.25°规则网格 | 北纬20°-26° | 东经109°-118° | 925个候选坐标",
        font=body,
        fill="#43576a",
    )
    for lon in range(109, 119):
        x, _ = xy(20, lon)
        draw.line([(x, top), (x, bottom)], fill="#e9eef0", width=2)
        draw.text((x - 25, bottom + 12), f"{lon}°E", font=small, fill="#536775")
    for lat in range(20, 27):
        _, y = xy(lat, 109)
        draw.line([(left, y), (right, y)], fill="#e9eef0", width=2)
        draw.text((31, y - 10), f"{lat}°N", font=small, fill="#536775")
    draw.rectangle((left, top, right, bottom), outline="#a7b9c2", width=2)

    for row in grid.itertuples(index=False):
        x, y = xy(row.latitude, row.longitude)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#acbac2")
    for assets, color, radius in [
        (solar, "#d77543", 5),
        (wind, "#117c80", 6),
    ]:
        for row in assets.itertuples(index=False):
            x, y = xy(getattr(row, "Latitude"), getattr(row, "Longitude"))
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    legend_y = 988
    for x, color, label in [
        (95, "#acbac2", "候选网格"),
        (320, "#117c80", "GEM风电项目"),
        (570, "#d77543", "GEM集中式光伏项目"),
    ]:
        draw.ellipse((x, legend_y, x + 13, legend_y + 13), fill=color)
        draw.text((x + 23, legend_y - 6), label, font=small, fill="#334b5c")
    draw.text(
        (95, 1022),
        "仅展示经纬度外框和项目散点；灰点尚未按广东省界、邻近圈和海上风电带裁剪。",
        font=small,
        fill="#a4483b",
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    image.save(FIGURES / "candidate_grid_v0_1_preview.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    wind = load_assets(WIND, "Data")
    solar = load_assets(SOLAR, "Utility-Scale (1 MW+)")
    grid = make_grid(wind, solar)
    assert len(grid) == 925
    assert not grid.duplicated(["latitude", "longitude"]).any()
    grid.to_csv(OUTPUT / "candidate_grid_v0_1_envelope.csv", index=False, encoding="utf-8-sig")
    draw_map(grid, wind, solar)

    assets = pd.concat([wind, solar], ignore_index=True)
    nearest = nearest_distance_km(
        assets[["Latitude", "Longitude"]].to_numpy(),
        grid[["latitude", "longitude"]].to_numpy(),
    )
    print(f"grid_points={len(grid)}")
    print(f"wind_projects_known_start_by_2025={len(wind)}")
    print(f"solar_projects_known_start_by_2025={len(solar)}")
    print(f"project_to_nearest_grid_median_km={np.median(nearest):.2f}")
    print(f"project_to_nearest_grid_max_km={np.max(nearest):.2f}")
    print(f"projects_outside_envelope={sum(~assets['Latitude'].between(LAT_MIN, LAT_MAX) | ~assets['Longitude'].between(LON_MIN, LON_MAX))}")


if __name__ == "__main__":
    main()
