"""正式真实缺口样本截0；只读取已保存的日周期回归+AR(1) MI，不拟合或重抽。"""

from __future__ import annotations

# 一、复用原正式流程的纯导出和核验函数，不调用任何模型拟合入口。
import argparse
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import PROJECT_ROOT
from src.preprocess.fill_power_real_missing import (
    DRAW_COLUMNS, TARGET, TIME, audit_frames, build_export_frames,
    check_protected, digest, load_inputs, load_protocol as load_parent_protocol, save_json,
)
from src.preprocess.power_imputation_methods import ImputationResult


# 二、固定正式版本与文件名，旧目录只读，新目录不会覆盖原始缺失副本。
DEFAULT_CONFIG = PROJECT_ROOT / "configs/power_real_imputation_clipped_v2.json"
ORIGINAL = "target_original_missing_15min.csv"
FILLED = "target_filled_median_15min.csv"
MULTIPLE = "target_multiple_imputations_15min.csv"


def read_table(path):
    # 往返精度保证已知数值逐值不变；整列推断避免空白gap_id的分块类型警告。
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def load_protocol(path=DEFAULT_CONFIG):
    # 明确只允许原模型的保存样本做max(x,0)，不能通过配置悄悄切换模型或重拟合。
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    fixed = {"parent_config": "configs/power_real_imputation_v1.json",
        "method": "calendar_ar1_mi", "postprocess": "max_generated_missing_samples_with_zero",
        "refit": False, "resample": False, "modify_observations": False,
        "weather_allowed": False, "forecast_experiments_allowed": False}
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError("Only saved established-model samples may be clipped")
    # 输出限制在独立的正式截0目录，防止回写源数据或人工实验目录。
    for key, prefix in [("data_directory", "data_processed/power/real_imputation_clipped_"),
                        ("report_directory", "outputs/power_imputation/real_clipped_")]:
        relative = Path(config[key])
        if relative.is_absolute() or not config[key].startswith(prefix) or ".." in relative.parts:
            raise ValueError("Clipped outputs must use dedicated project directories")
        if not (PROJECT_ROOT/relative).resolve().is_relative_to(PROJECT_ROOT.resolve()):
            raise ValueError("Output path escapes the project")
    return config


def load_parent(config):
    # 先核对原正式版本及其输入、代码、产物指纹；不读取人工答案或探索比较结果。
    parent_path = PROJECT_ROOT/config["parent_config"]
    parent, parameters = load_parent_protocol(parent_path)
    data = PROJECT_ROOT/parent["data_directory"]
    manifest_path = PROJECT_ROOT/parent["report_directory"]/"run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["config"] != parent or manifest["model_parameters"] != parameters:
        raise ValueError("Established real-fill configuration changed")
    protected = {}
    for key in ["protected_hashes", "code_hashes", "output_hashes"]:
        protected.update(manifest[key])
    for path in [parent_path, manifest_path]:
        protected[str(path.relative_to(PROJECT_ROOT))] = digest(path)
    check_protected(protected)
    # 原六列数据和原100份完整插补必须一一对应，不能把后续排除零值的实验当输入。
    source, inventory = load_inputs(parent)
    pd.testing.assert_frame_equal(read_table(data/ORIGINAL), source)
    return source, inventory, read_table(data/FILLED), read_table(data/MULTIPLE), protected, parent


def clip_frames(source, inventory, old_filled, old_multiple):
    # 1. 对旧样本先做原正式导出检查，拒绝错位、NaN或被改动的原观测。
    if list(old_multiple.columns) != [TIME, "is_imputed", "gap_id", *DRAW_COLUMNS]:
        raise ValueError("Expected exactly the original 100 imputation columns")
    missing = source[TARGET].isna().to_numpy()
    raw = old_multiple.loc[missing, DRAW_COLUMNS].to_numpy(dtype=float).T.copy()
    audit_frames(source, old_filled, old_multiple, ImputationResult(np.median(raw, axis=0), raw))
    # 2. 唯一数值操作：原缺失位置的每个负抽样值置0；正值、零值和抽样顺序不变。
    samples = np.maximum(raw, 0.0)
    result = ImputationResult(np.median(samples, axis=0), samples)
    filled, multiple = build_export_frames(source, inventory, result)
    audit_frames(source, filled, multiple, result)
    # 3. 每个实际改变的单元格保留前后值，便于逐项核对，不构造新的缺口或答案。
    draw_indices, slot_indices = np.nonzero(raw < 0)
    changes = pd.DataFrame({TIME: source.loc[missing, TIME].to_numpy()[slot_indices],
        "gap_id": old_filled.loc[missing, "gap_id"].to_numpy()[slot_indices],
        "imputation_column": np.asarray(DRAW_COLUMNS)[draw_indices],
        "before": raw[draw_indices, slot_indices], "after": np.zeros(len(draw_indices))})
    # 4. 中位数、90%逐点区间和标准差由截0后的100份重算，不沿用旧负概率。
    summary = {"calendar_slots": len(source), "observed_preserved": int((~missing).sum()),
        "original_zero_count": int(source[TARGET].eq(0).sum()), "filled_slots": int(missing.sum()),
        "gap_count": len(inventory), "n_imputations": len(DRAW_COLUMNS),
        "generated_values": int(raw.size), "negative_samples_before": int((raw < 0).sum()),
        "negative_samples_after": int((samples < 0).sum()),
        "timestamps_with_clipped_samples": int((raw < 0).any(axis=0).sum()),
        "median_values_changed": int((np.median(raw, axis=0) != result.point).sum()),
        "original_missing_copy_preserved": True, "refit": False, "resample": False,
        "weather_used": False, "forecast_experiments_started": False}
    return filled, multiple, changes, summary


def decompressed_digest(path):
    # 逐块检查gzip解压内容，确认压缩版与普通CSV相同，而不是两个不同的数据版本。
    result = hashlib.sha256()
    with gzip.open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def audit(config):
    # 1. 审计只读：再次检查原正式版本，并从保存样本重算max(x,0)，绝不重新抽样。
    source, inventory, old_filled, old_multiple, protected, parent = load_parent(config)
    expected_filled, expected_multiple, expected_changes, expected_summary = clip_frames(
        source, inventory, old_filled, old_multiple)
    data, output = PROJECT_ROOT/config["data_directory"], PROJECT_ROOT/config["report_directory"]
    manifest = json.loads((output/"run_manifest.json").read_text(encoding="utf-8"))
    if manifest["config"] != config or manifest["parent_protected_hashes"] != protected:
        raise ValueError("Clipped version does not match its established parent")
    # 2. 新文件逐值相等；原缺失副本要求字节相同，100份的所有已知值保持原样。
    for name, expected in [(FILLED, expected_filled), (MULTIPLE, expected_multiple)]:
        expected = expected.copy(deep=True)
        expected["gap_id"] = expected["gap_id"].mask(expected["gap_id"].eq(""))
        pd.testing.assert_frame_equal(read_table(data/name), expected)
        if decompressed_digest(data/(name+".gz")) != digest(data/name):
            raise AssertionError("Compressed and plain CSV differ")
    pd.testing.assert_frame_equal(read_table(output/"clipping_changes.csv"), expected_changes)
    if digest(data/ORIGINAL) != digest(PROJECT_ROOT/parent["data_directory"]/ORIGINAL):
        raise AssertionError("Original missing copy changed")
    summary = json.loads((output/"quality_summary.json").read_text(encoding="utf-8"))
    if any(summary.get(key) != value for key, value in expected_summary.items()):
        raise AssertionError("Clipping counts or provenance differ")
    # 3. 哈希保护覆盖源数据、原验证、原模型产物及新后处理代码，删除探索不影响审计。
    for key in ["code_hashes", "output_hashes"]:
        check_protected(manifest[key])
    return {"passed": True, **expected_summary, "all_known_values_unchanged_in_100_versions": True,
        "positive_generated_samples_unchanged": True, "only_generated_negatives_changed": True,
        "uncertainty_recomputed_from_clipped_samples": True, "protected_files_unchanged": True,
        "gzip_matches_plain_csv": True}


def clip(config):
    # 1. 已存在的成品只审计，不覆盖旧文件；不完整目录则报错，避免混入上次残留。
    data, output = PROJECT_ROOT/config["data_directory"], PROJECT_ROOT/config["report_directory"]
    if data.exists() or output.exists():
        if (output/"run_manifest.json").is_file():
            return audit(config)
        raise FileExistsError("Partial clipping output exists; review before rerunning")
    source, inventory, old_filled, old_multiple, protected, parent = load_parent(config)
    filled, multiple, changes, summary = clip_frames(source, inventory, old_filled, old_multiple)
    # 2. 只写新版本；原NaN副本直接复制，正式100份样本只做已经核验过的截0。
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    shutil.copyfile(PROJECT_ROOT/parent["data_directory"]/ORIGINAL, data/ORIGINAL)
    for name, frame in [(FILLED, filled), (MULTIPLE, multiple)]:
        frame.to_csv(data/name, index=False, encoding="utf-8-sig", chunksize=5000)
        with (data/name).open("rb") as src, gzip.open(data/(name+".gz"), "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
    changes.to_csv(output/"clipping_changes.csv", index=False, encoding="utf-8-sig")
    save_json(output/"quality_summary.json", {"run_id": config["run_id"], **summary,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "parent_config": config["parent_config"], "postprocess": config["postprocess"]})
    # 3. 指纹沿用原正式产物的保护范围，不把已获准删除的探索结果加入新依赖。
    check_protected(protected)
    generated = [path for directory in [data, output] for path in directory.iterdir() if path.is_file()]
    code = [Path(__file__).resolve(), DEFAULT_CONFIG]
    save_json(output/"run_manifest.json", {"config": config, "parent_protected_hashes": protected,
        "code_hashes": {str(path.relative_to(PROJECT_ROOT)): digest(path) for path in code},
        "output_hashes": {str(path.relative_to(PROJECT_ROOT)): digest(path) for path in generated}})
    # 4. 从磁盘读回所有成品检查，只有逐值通过后才写完成核验记录。
    checks = audit(config)
    save_json(output/"integrity_checks.json", checks)
    return checks


def main():
    # 默认只读核验；只有显式--stage clip才生成正式截0版本，不启动其他任务。
    parser = argparse.ArgumentParser(description="Clip saved real-gap MI samples to zero without refitting")
    parser.add_argument("--stage", choices=["clip", "audit"], default="audit")
    config = load_protocol()
    result = clip(config) if parser.parse_args().stage == "clip" else audit(config)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
