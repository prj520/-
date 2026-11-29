from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
from docx import Document

from src.paths import DOCS, GEM_ASSETS, POWER_SOURCE

DOCX = DOCS / "plan" / "EMS_广东新能源课题实施方案_V0.1.docx"
CSV = POWER_SOURCE
PDF = DOCS / "references" / "陈文杰_气象传感器位置优化_EAAI_2026.pdf"
XLSX_FILES = [
    GEM_ASSETS / "Geothermal-Power-Tracker-March-2026-Final.xlsx",
    GEM_ASSETS / "Global-Bioenergy-Power-Tracker-GBPT-V3.xlsx",
    GEM_ASSETS / "Global-Hydropower-Tracker-March-2026.xlsx",
    GEM_ASSETS / "Global-Solar-Power-Tracker-February-2026.xlsx",
    GEM_ASSETS / "Global-Wind-Power-Tracker-February-2026.xlsx",
    GEM_ASSETS / "Global-Nuclear-Power-Tracker-September-2025.xlsx",
]


def docx_summary() -> dict:
    doc = Document(DOCX)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    tables = []
    for table in doc.tables:
        rows = []
        for row in table.rows[:8]:
            rows.append([cell.text.strip() for cell in row.cells])
        tables.append(rows)
    return {
        "file": str(DOCX),
        "paragraph_count": len(paragraphs),
        "paragraphs": paragraphs[:160],
        "tables": tables,
    }


def read_csv_header() -> dict:
    encodings = ["utf-8-sig", "gb18030", "utf-8"]
    last_error = None
    for enc in encodings:
        try:
            df = pd.read_csv(CSV, encoding=enc, nrows=5000)
            full_rows = sum(1 for _ in open(CSV, "r", encoding=enc, errors="replace")) - 1
            return {
                "file": str(CSV),
                "encoding": enc,
                "estimated_rows": full_rows,
                "columns": list(df.columns),
                "dtypes": {c: str(t) for c, t in df.dtypes.items()},
                "sample": df.head(5).where(pd.notna(df.head(5)), None).to_dict(orient="records"),
                "missing_in_sample": df.isna().sum().to_dict(),
                "unique_counts_sample": {c: int(df[c].nunique(dropna=True)) for c in df.columns[:30]},
            }
        except Exception as exc:  # noqa: BLE001
            last_error = repr(exc)
    return {"file": str(CSV), "error": last_error}


def xlsx_summary(path: Path) -> dict:
    xls = pd.ExcelFile(path)
    sheets = []
    for sheet in xls.sheet_names[:8]:
        df = pd.read_excel(path, sheet_name=sheet, nrows=8)
        sheets.append(
            {
                "sheet": sheet,
                "columns": [str(c) for c in df.columns],
                "sample": df.head(3).where(pd.notna(df.head(3)), None).to_dict(orient="records"),
            }
        )
    return {"file": str(path), "sheet_names": xls.sheet_names, "sheets": sheets}


def pdf_summary() -> dict:
    if not PDF.exists():
        return {"file": str(PDF), "status": "not supplied locally"}
    try:
        from pypdf import PdfReader
    except ImportError:
        return {"file": str(PDF), "status": "pypdf is not installed"}
    reader = PdfReader(PDF)
    pages = []
    full_text_parts = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        full_text_parts.append(text)
        if i < 10:
            pages.append({"page": i + 1, "text": text[:2500]})
    text_all = "\n".join(full_text_parts)
    keywords = [
        "sensor",
        "placement",
        "optimization",
        "mutual information",
        "genetic",
        "greedy",
        "algorithm",
        "Gaussian",
        "weather",
        "forecast",
        "power",
    ]
    hits = {}
    low = text_all.lower()
    for key in keywords:
        hits[key] = low.count(key.lower())
    return {
        "file": str(PDF),
        "pages": len(reader.pages),
        "first_pages": pages,
        "keyword_hits": hits,
    }


def main() -> None:
    summary = {
        "docx": docx_summary(),
        "csv": read_csv_header(),
        "xlsx": [xlsx_summary(path) for path in XLSX_FILES],
        "pdf": pdf_summary(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
