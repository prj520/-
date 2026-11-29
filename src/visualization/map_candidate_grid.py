from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.paths import FIGURES, GEOGRAPHY_RAW
from src.preprocess.build_candidate_grid import OUTPUT, WIND, load_assets, nearest_distance_km


SOURCE = GEOGRAPHY_RAW / "geoboundaries_china_adm1_simplified.geojson"
ENVELOPE = OUTPUT / "candidate_grid_v0_1_envelope.csv"


def polygons(feature: dict) -> list[list[list[list[float]]]]:
    geometry = feature["geometry"]
    if geometry["type"] == "MultiPolygon":
        return geometry["coordinates"]
    if geometry["type"] == "Polygon":
        return [geometry["coordinates"]]
    raise ValueError(f"Unsupported geometry: {geometry['type']}")


def contains_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    previous_x, previous_y = ring[-1]
    for current_x, current_y in ring:
        if (current_y > lat) != (previous_y > lat):
            crossing_x = current_x + (
                (lat - current_y) * (previous_x - current_x) / (previous_y - current_y)
            )
            if lon < crossing_x:
                inside = not inside
        previous_x, previous_y = current_x, current_y
    return inside


def contains_feature(lon: float, lat: float, feature: dict) -> bool:
    for polygon in polygons(feature):
        if contains_ring(lon, lat, polygon[0]) and not any(
            contains_ring(lon, lat, hole) for hole in polygon[1:]
        ):
            return True
    return False


def draw_map(
    geojson: dict, guangdong: dict, grid: pd.DataFrame, wind: pd.DataFrame
) -> None:
    image = Image.new("RGB", (1660, 1220), "#ffffff")
    draw = ImageDraw.Draw(image)
    land_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    land_draw = ImageDraw.Draw(land_layer)
    font_path = r"C:/Windows/Fonts/msyh.ttc"
    title = ImageFont.truetype(font_path, 37)
    body = ImageFont.truetype(font_path, 21)
    small = ImageFont.truetype(font_path, 17)
    left, right, top, bottom = 105, 1525, 175, 1050
    lat_min, lat_max = 20.0, 26.0
    lon_min, lon_max = 109.0, 118.0

    def xy(lat: float, lon: float) -> tuple[float, float]:
        x = left + (lon - lon_min) / (lon_max - lon_min) * (right - left)
        y = top + (lat_max - lat) / (lat_max - lat_min) * (bottom - top)
        return x, y

    def paint_feature(feature: dict, fill: str, outline: str) -> None:
        for polygon in polygons(feature):
            exterior = [xy(lat, lon) for lon, lat in polygon[0]]
            land_draw.polygon(exterior, fill=fill, outline=outline, width=2)
            for hole in polygon[1:]:
                land_draw.polygon([xy(lat, lon) for lon, lat in hole], fill=(0, 0, 0, 0))

    draw.text((105, 35), "广东新能源预测：气象候选网格 v0.2", font=title, fill="#203a4c")
    draw.text(
        (105, 100), "广东省界内 + 相邻一圈 + 海上风电带 | 0.25°规则网格",
        font=body,
        fill="#445a68",
    )

    for feature in geojson["features"]:
        if feature is guangdong:
            continue
        points = [p for poly in polygons(feature) for ring in poly for p in ring]
        if not points:
            continue
        if (min(p[0] for p in points) <= lon_max
            and max(p[0] for p in points) >= lon_min
            and min(p[1] for p in points) <= lat_max
            and max(p[1] for p in points) >= lat_min):
            paint_feature(feature, "#f2f3f0", "#c8d1d0")
    paint_feature(guangdong, "#e2f0e7", "#658d82")
    cropped_land = land_layer.crop((left, top, right + 1, bottom + 1))
    image.paste(cropped_land, (left, top), cropped_land)

    for lon in range(109, 119):
        x, _ = xy(20, lon)
        draw.line([(x, top), (x, bottom)], fill="#edf1f2", width=1)
        draw.text((x - 25, bottom + 9), f"{lon}°E", font=small, fill="#526675")
    for lat in range(20, 27):
        _, y = xy(lat, 109)
        draw.line([(left, y), (right, y)], fill="#edf1f2", width=1)
        draw.text((35, y - 10), f"{lat}°N", font=small, fill="#526675")
    draw.rectangle((left, top, right, bottom), outline="#9fb0b9", width=2)

    colors = {
        "outside": "#d5dcdf",
        "neighbor_ring": "#7392a4",
        "inside_guangdong": "#27627a",
        "offshore_wind": "#0b8990",
    }
    for role in ["outside", "neighbor_ring", "inside_guangdong", "offshore_wind"]:
        for row in grid.loc[grid["role"].eq(role)].itertuples(index=False):
            x, y = xy(row.latitude, row.longitude)
            radius = 3 if role == "outside" else 5
            if role == "offshore_wind":
                draw.polygon(
                    [(x, y - 7), (x + 7, y), (x, y + 7), (x - 7, y)],
                    fill=colors[role],
                )
            else:
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    fill=colors[role],
                )

    offshore = wind.loc[wind["Installation Type"].astype(str).str.contains("offshore", case=False)]
    for row in offshore.itertuples(index=False):
        x, y = xy(getattr(row, "Latitude"), getattr(row, "Longitude"))
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#d25e3f")

    legend = [
        (105, "#27627a", "广东省界内"),
        (335, "#7392a4", "省界相邻一圈"),
        (600, "#0b8990", "海上风电带补点"),
        (900, "#d5dcdf", "外框其余点"),
        (1130, "#d25e3f", "海上风电项目"),
    ]
    for x, color, label in legend:
        draw.ellipse((x, 1120, x + 15, 1135), fill=color)
        draw.text((x + 23, 1113), label, font=small, fill="#334b5c")
    draw.text(
        (105, 1170),
        "省界：geoBoundaries gbOpen 中国ADM1简化版（2019）；项目：GEM 2026年2月版。",
        font=small,
        fill="#657784",
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    image.save(FIGURES / "candidate_grid_v0_2_guangdong_map.png")


def main() -> None:
    geojson = json.loads(SOURCE.read_text(encoding="utf-8"))
    matches = [
        feature for feature in geojson["features"]
        if feature["properties"]["shapeName"] == "Guangzhou Province"
    ]
    if len(matches) != 1:
        raise ValueError("Expected one Guangdong geometry in the source ADM1 file")
    guangdong = matches[0]
    points = [p for poly in polygons(guangdong) for ring in poly for p in ring]
    bounds = (
        min(p[0] for p in points), min(p[1] for p in points),
        max(p[0] for p in points), max(p[1] for p in points),
    )
    if not (109.5 < bounds[0] < 110 and 20 < bounds[1] < 20.5
            and 117 < bounds[2] < 117.5 and 25.4 < bounds[3] < 25.8):
        raise ValueError(f"Source feature does not have Guangdong bounds: {bounds}")

    grid = pd.read_csv(ENVELOPE)
    wind = load_assets(WIND, "Data")
    offshore = wind.loc[
        wind["Installation Type"].astype(str).str.contains("offshore", case=False)
    ]
    point_lookup = {
        (round(row.latitude, 2), round(row.longitude, 2)): row.grid_id
        for row in grid.itertuples(index=False)
    }
    inside_ids = {
        row.grid_id for row in grid.itertuples(index=False)
        if contains_feature(row.longitude, row.latitude, guangdong)
    }
    if not (100 <= len(inside_ids) <= 500):
        raise ValueError(f"Unexpected Guangdong grid count: {len(inside_ids)}")

    def neighbor_ids(ids: set[str]) -> set[str]:
        selected = grid.loc[grid["grid_id"].isin(ids)]
        result = set()
        for row in selected.itertuples(index=False):
            for dlat in (-0.25, 0.0, 0.25):
                for dlon in (-0.25, 0.0, 0.25):
                    key = (round(row.latitude + dlat, 2), round(row.longitude + dlon, 2))
                    if key in point_lookup:
                        result.add(point_lookup[key])
        return result

    first_ring_ids = neighbor_ids(inside_ids) - inside_ids
    offshore_nearest = nearest_distance_km(
        offshore[["Latitude", "Longitude"]].to_numpy(),
        grid[["latitude", "longitude"]].to_numpy(),
    )
    offshore_center_ids = set()
    grid_coords = grid[["latitude", "longitude"]].to_numpy()
    for lat, lon in offshore[["Latitude", "Longitude"]].to_numpy():
        delta = (grid_coords - [lat, lon]) ** 2
        offshore_center_ids.add(grid.iloc[np.argmin(delta.sum(axis=1))]["grid_id"])
    offshore_ids = neighbor_ids(offshore_center_ids) - inside_ids - first_ring_ids

    grid["role"] = "outside"
    grid.loc[grid["grid_id"].isin(inside_ids), "role"] = "inside_guangdong"
    grid.loc[grid["grid_id"].isin(first_ring_ids), "role"] = "neighbor_ring"
    grid.loc[grid["grid_id"].isin(offshore_ids), "role"] = "offshore_wind"
    grid["recommended"] = grid["role"].ne("outside")
    recommended_coords = grid.loc[grid["recommended"], ["latitude", "longitude"]].to_numpy()
    project_distance = nearest_distance_km(
        offshore[["Latitude", "Longitude"]].to_numpy(), recommended_coords
    )
    if project_distance.max() > 20:
        raise ValueError(f"Offshore project too far from candidate grid: {project_distance.max():.2f} km")
    grid.to_csv(OUTPUT / "candidate_grid_v0_2_all_with_roles.csv", index=False, encoding="utf-8-sig")
    grid.loc[grid["recommended"]].to_csv(
        OUTPUT / "candidate_grid_v0_2_recommended.csv", index=False, encoding="utf-8-sig"
    )
    feature = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {
                "name": "Guangdong",
                "source_name": guangdong["properties"]["shapeName"],
                "source_shape_id": guangdong["properties"]["shapeID"],
            },
            "geometry": guangdong["geometry"],
        }],
    }
    (OUTPUT / "guangdong_boundary_extracted.geojson").write_text(
        json.dumps(feature, ensure_ascii=False), encoding="utf-8"
    )
    draw_map(geojson, guangdong, grid, wind)

    print(grid["role"].value_counts().to_string())
    print(f"recommended={grid['recommended'].sum()}")
    print(f"offshore_projects={len(offshore)}")
    print(f"offshore_project_nearest_envelope_grid_max_km={offshore_nearest.max():.2f}")
    print(f"offshore_project_nearest_recommended_grid_max_km={project_distance.max():.2f}")
    print(f"boundary_bounds={bounds}")


if __name__ == "__main__":
    main()
