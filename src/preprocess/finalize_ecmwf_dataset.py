"""Finalize the authorized 435-day EC scope; clean only verified redundant batches."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time

sys.dont_write_bytecode = True
VARIABLES = ['wind_speed_10m', 'wind_speed_100m', 'wind_direction_100m',
             'shortwave_radiation_instant', 'cloud_cover', 'temperature_2m',
             'relative_humidity_2m', 'pressure_msl']
FIELDS = ['grid_id', 'requested_latitude', 'requested_longitude', 'response_latitude',
          'response_longitude', 'run_init_utc', 'decision_time_local', 'valid_time_local',
          'lead_hours', *VARIABLES]
LEGACY_FIELDS = [x for x in FIELDS if x != 'decision_time_local']
ROWS_PER_DAY = 925 * 24
BAD = {'2025-08-06','2025-08-07','2025-08-08','2025-08-09',
       '2025-08-10','2025-08-11','2026-06-12','2026-06-24'}

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def save(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def check(condition, message):
    if not condition:
        raise ValueError(message)

def inside(path, parent):
    check(not path.is_symlink() and not path.is_junction(), 'Linked path forbidden: ' + str(path))
    resolved = path.resolve()
    check(resolved.is_relative_to(parent.resolve()), 'Path outside intended directory: ' + str(path))
    return resolved

def context(project):
    project = project.resolve()
    base = project / 'data_processed/weather_nwp/ecmwf_ifs'
    scope = base / 'experiment_scope_v1'
    with (scope / 'eligible_ec_days.csv').open(encoding='utf-8-sig', newline='') as f:
        entries = list(csv.DictReader(f))
    dates = [r['target_date_local'] for r in entries]
    check(len(entries) == 435 and dates == sorted(set(dates)), 'Expected 435 distinct chronological dates')
    check(not BAD.intersection(dates), 'Excluded dates reintroduced')
    check(read(scope / 'scope_summary.json')['ec_excluded_days'] == sorted(BAD), 'Scope changed')
    grid_path = project / 'data_processed/geography/candidate_grid_v0_1_envelope.csv'
    with grid_path.open(encoding='utf-8-sig', newline='') as f:
        grid = {r['grid_id']: (float(r['latitude']), float(r['longitude'])) for r in csv.DictReader(f)}
    check(len(grid) == 925, 'Grid changed')
    check(digest(grid_path) == read(scope / 'scope_summary.json')['grid_sha256'], 'Grid hash changed')
    return project, base, scope, entries, grid

def verify_merged(path, per_day):
    """Read the complete gzip including CRC and compare every decompressed day byte-for-byte."""
    rows = 0
    with gzip.open(path, 'rb') as f:
        check(f.readline() == (','.join(FIELDS) + '\n').encode(), 'Merged header differs')
        for index, day in enumerate(per_day, 1):
            h = hashlib.sha256()
            for _ in range(ROWS_PER_DAY):
                line = f.readline()
                check(bool(line), 'Merged file ends early: ' + day['date'])
                h.update(line)
                rows += 1
            check(h.hexdigest() == day['merged_day_content_sha256'], 'Merged day content mismatch: ' + day['date'])
            if index % 100 == 0 or index == len(per_day):
                print(f'READBACK {index}/{len(per_day)} days; rows={rows:,}', flush=True)
        check(f.read(1) == b'', 'Unexpected trailing rows')
    check(rows == 9657000, 'Wrong final row count')
    return rows

def consolidate(project):
    project, base, scope, entries, grid = context(project)
    target = base / 'weather_hourly_long.csv.gz'
    partial = base / 'weather_hourly_long.csv.gz.partial'
    check(not target.exists() and not partial.exists(), 'Refusing to overwrite existing merged file/partial')
    check(not (base / 'finalization_manifest.json').exists(), 'Existing finalization manifest')
    before = digest(project / 'data_raw/weather_nwp/ecmwf_ifs/download_progress.json')
    summary_scope = read(scope / 'scope_summary.json')
    start = time.monotonic()
    per_day = []
    minima = [math.inf] * 8
    maxima = [-math.inf] * 8
    common_units = None
    raw_source_hashes = []
    filled_decision_rows = 0
    preview = base / ('preview_' + entries[0]['target_date_local'] + '.csv')
    check(not preview.exists(), 'Preview already exists')
    with gzip.open(partial, 'wb', compresslevel=6) as output:
        output.write((','.join(FIELDS) + '\n').encode())
        for index, entry in enumerate(entries, 1):
            day = entry['target_date_local']
            day_date = dt.date.fromisoformat(day)
            source = inside(project / entry['forecast_csv_gz'], base / 'days')
            quality_path = inside(project / entry['quality_summary_json'], base / 'days')
            check(digest(quality_path) == entry['quality_summary_sha256'], 'Quality changed: ' + day)
            quality = read(quality_path)
            check(quality['null_values_by_variable'] == {} and quality['variables'] == VARIABLES, 'Quality failed: ' + day)
            check(quality['candidate_grid_points'] == 925 and quality['hourly_rows'] == ROWS_PER_DAY, 'Coverage failed: ' + day)
            expected_run = (day_date - dt.timedelta(days=2)).isoformat() + 'T18:00Z'
            expected_decision = (day_date - dt.timedelta(days=1)).isoformat() + 'T12:00'
            check(entry['run_init_utc'] == expected_run and entry['decision_time_local'] == expected_decision, 'Protocol time changed')
            check(quality['run_init_utc'] == expected_run and quality['target_date_local'] == day, 'Quality date/run differs')
            if common_units is None:
                common_units = quality['units']
            check(quality['units'] == common_units, 'Unit mismatch: ' + day)
            source_sha = digest(source)
            hours = {f'{day}T{h:02d}:00': h for h in range(24)}
            grid_masks = {}
            response_coordinates = set()
            buffer = bytearray()
            count = 0
            with gzip.open(source, 'rt', encoding='utf-8-sig', newline='') as f:
                reader = csv.reader(f)
                header = next(reader)
                check(header in (FIELDS, LEGACY_FIELDS), 'Unexpected fields: ' + day)
                legacy = header == LEGACY_FIELDS
                for row in reader:
                    check(len(row) == len(header), 'Wrong number of values: ' + day)
                    if legacy:
                        row.insert(6, expected_decision)
                        filled_decision_rows += 1
                    grid_id = row[0]
                    check(grid_id in grid, 'Unknown candidate point: ' + grid_id)
                    check((float(row[1]), float(row[2])) == grid[grid_id], 'Requested grid coordinate changed: ' + day)
                    response = float(row[3]), float(row[4])
                    check(all(math.isfinite(v) for v in response), 'Invalid response coordinates')
                    check(abs(response[0]-grid[grid_id][0]) <= 0.5 and abs(response[1]-grid[grid_id][1]) <= 0.5, 'Response too far from requested grid')
                    response_coordinates.add(response)
                    check(row[5] == expected_run and row[6] == expected_decision, 'Row run/decision mismatch: ' + day)
                    check(row[7] in hours, 'Invalid target hour: ' + day)
                    hour = hours[row[7]]
                    mask = grid_masks.get(grid_id, 0)
                    check(not mask & (1 << hour), 'Duplicate grid-hour: ' + day)
                    grid_masks[grid_id] = mask | (1 << hour)
                    check(float(row[8]) == 22 + hour, 'Lead-hour mismatch: ' + day)
                    for column, raw_value in enumerate(row[9:]):
                        value = float(raw_value)
                        check(math.isfinite(value), 'Null/nonfinite weather: ' + day + ' ' + VARIABLES[column])
                        if value < minima[column]: minima[column] = value
                        if value > maxima[column]: maxima[column] = value
                    # Strictly validated fields contain no CSV separators/quotes/newlines.
                    check(all(not any(c in value for c in ',\r\n"') for value in row), 'Unexpected CSV quoting required')
                    buffer.extend((','.join(row) + '\n').encode('utf-8'))
                    count += 1
            check(count == ROWS_PER_DAY and len(grid_masks) == 925, 'Missing rows/points: ' + day)
            check(all(mask == (1 << 24)-1 for mask in grid_masks.values()), 'Incomplete point-day: ' + day)
            check(len(response_coordinates) == 925, 'Duplicate response coordinates: ' + day)
            check(digest(source) == source_sha, 'Source changed while reading')
            h = hashlib.sha256(buffer).hexdigest()
            output.write(buffer)
            per_day.append({'date': day, 'rows': count, 'grid_points': len(grid_masks),
                            'hours_per_grid': 24, 'weather_missing_or_nonfinite': 0,
                            'source_csv_gz': str(source.relative_to(project)), 'source_sha256': source_sha,
                            'merged_day_content_sha256': h})
            raw_source_hashes.append({'date': day, 'source_csv_gz': str(source.relative_to(project)), 'sha256': source_sha})
            if index == 1:
                preview.write_bytes(b'\xef\xbb\xbf' + (','.join(FIELDS) + '\n').encode() + buffer)
            if index % 10 == 0 or index == len(entries):
                print(f'MERGE {index}/435 days; rows={index * ROWS_PER_DAY:,}; elapsed={time.monotonic()-start:.1f}s', flush=True)
    print('Full merge complete; starting complete compressed-file readback', flush=True)
    verified_rows = verify_merged(partial, per_day)
    check(digest(project / 'data_raw/weather_nwp/ecmwf_ifs/download_progress.json') == before, 'Original progress changed')
    partial.replace(target)
    with (base / 'daily_quality.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_day[0]))
        writer.writeheader()
        writer.writerows(per_day)
    quality_summary = {
        'finalized_at_utc': now(), 'scope_id': 'ec_fixed_protocol_experiment_scope_v1',
        'finalized_scope_complete': True, 'original_download_goal_days': 443,
        'original_download_complete': False, 'excluded_target_days': sorted(BAD),
        'first_target_date_local': entries[0]['target_date_local'], 'last_target_date_local': entries[-1]['target_date_local'],
        'eligible_target_days': 435, 'calendar_window_days': 460,
        'candidate_grid_points': 925, 'hourly_rows': verified_rows,
        'hours_per_grid_per_target_day': 24, 'variables': VARIABLES, 'units': common_units,
        'forecast_lead_hours': [22,45], 'grid_sha256': summary_scope['grid_sha256'],
        'weather_missing_or_nonfinite': 0, 'duplicate_grid_hours': 0,
        'variable_ranges': {v:{'min':lo,'max':hi} for v,lo,hi in zip(VARIABLES,minima,maxima)},
        'merged_file': str(target.relative_to(project)), 'merged_file_bytes': target.stat().st_size,
        'merged_file_sha256': digest(target), 'full_csv_row_validation_passed': True,
        'full_gzip_readback_and_day_content_hash_check_passed': True,
        'decision_time_rows_added_from_existing_protocol': filled_decision_rows,
        'weather_values_modified': False, 'imputation_performed': False,
        'weather_resolution': 'hourly; power target remains 15 minutes',
        'row_order': 'target date ascending, original within-day row order retained',
        'cache_cleanup': 'not_started', 'elapsed_seconds': round(time.monotonic()-start,2),
    }
    save(base / 'quality_summary.json', quality_summary)
    save(base / 'finalization_manifest.json', {'created_at_utc':now(), 'original_progress_sha256':before,
         'merged_file_sha256':quality_summary['merged_file_sha256'], 'source_daily_files':raw_source_hashes,
         'daily_content_checks':per_day})
    source = Path(__file__).resolve()
    destination = project / 'src/preprocess/finalize_ecmwf_dataset.py'
    if source != destination:
        check(not destination.exists(), 'Refusing to overwrite existing source script')
        shutil.copy2(source, destination)
    (base / 'README_最终数据.md').write_text('''# EC 最终合并数据

435 个可用目标日已整理完成。原计划 443 天中的 8 个异常日经用户确认排除，原始下载完整标志仍为 false。

- weather_hourly_long.csv.gz：完整逐小时天气长表，9,657,000 行，925 点、8 个变量。Python 可直接读取压缩 CSV。
- preview_2025-05-28.csv：首个目标日的 22,200 行完整数据，供 Excel 查看；仅为样本。
- daily_quality.csv、quality_summary.json：逐日及整体检查结果。
- experiment_scope_v1：435 天可用清单、8 天排除原因及 460 天完整日历。
- finalization_manifest.json：逐日源文件及合并文件校验值。
- cache_cleanup_summary.json：缓存清理状态、数量与释放空间（清理执行后生成）。

每一行均检查了格点、起报、决策时间、目标小时、预报时效及 8 个气象数值，合并压缩文件已全量读回核验。
合并时检查 decision_time_local 列；若源表缺少该列，才按既定协议补齐。实际新增行数见质量摘要 decision_time_rows_added_from_existing_protocol；0 表示没有新增。没有修改任何气象数值。
没有插值，没有填补被排除日期。时间轴中的间断由完整日历保留，不能把缺口前后当成相邻小时。
气象仍为逐小时数据，出力标签仍为 15 分钟；本次没有训练模型。

完整表超过 Excel 行数上限，请用 Python/数据库读取。首日样本能由 Excel 完整打开。
清理范围只包含这 435 个合格日的 batch_NNN.json.gz。逐日 CSV、质量摘要、8 天异常缓存、窗口外缓存和复查证据保留。
历史文件下载进度不改写；本次已完成的是用户确认后的 435 天正式数据范围。
''', encoding='utf-8')
    print(json.dumps(quality_summary, ensure_ascii=False), flush=True)

def cleanup(project):
    project, base, scope, entries, grid = context(project)
    quality_path = base / 'quality_summary.json'
    quality = read(quality_path)
    manifest = read(base / 'finalization_manifest.json')
    target = base / 'weather_hourly_long.csv.gz'
    check(quality['full_csv_row_validation_passed'] and quality['full_gzip_readback_and_day_content_hash_check_passed'], 'Validation not complete')
    check(quality['hourly_rows'] == 9657000 and quality['eligible_target_days'] == 435, 'Wrong final scope')
    check(digest(target) == quality['merged_file_sha256'] == manifest['merged_file_sha256'], 'Merged data changed')
    eligible_dates = {e['target_date_local'] for e in entries}
    check({e['date'] for e in manifest['source_daily_files']} == eligible_dates, 'Manifest dates differ')
    for source in manifest['source_daily_files']:
        check(digest(project / source['source_csv_gz']) == source['sha256'], 'Preserved daily file changed')
    raw_root = inside(project / 'data_raw/weather_nwp/ecmwf_ifs', project / 'data_raw/weather_nwp')
    days_root = inside(raw_root / 'days', raw_root)
    progress_path = raw_root / 'download_progress.json'
    check(digest(progress_path) == manifest['original_progress_sha256'], 'Progress changed since merge')
    # Check every candidate absolute path and its hash before deleting any file. No recursive deletion.
    candidates = []
    for day in sorted(eligible_dates):
        folder = days_root / day
        if not folder.exists():
            continue
        folder = inside(folder, days_root)
        check(folder.name == day and day not in BAD, 'Unsafe cleanup date')
        for path in sorted(folder.iterdir()):
            if re.fullmatch(r'batch_\d{3}\.json\.gz', path.name):
                actual = inside(path, folder)
                check(actual.is_file() and actual.parent == folder, 'Unsafe cleanup target')
                candidates.append({'date':day, 'path':str(actual.relative_to(project)),
                                   'bytes':actual.stat().st_size, 'sha256':digest(actual)})
    save(base / 'cache_cleanup_plan.json', {'created_at_utc':now(), 'scope':'only 435 eligible dates',
         'files':candidates, 'file_count':len(candidates), 'bytes':sum(r['bytes'] for r in candidates)})
    deleted_count, deleted_bytes = 0, 0
    journal_path = base / 'cache_cleanup_journal.jsonl'
    with journal_path.open('a', encoding='utf-8', buffering=1) as journal:
        for record in candidates:
            path = inside(project / record['path'], days_root)
            check(path.parent.name in eligible_dates and path.parent.name not in BAD, 'Unsafe cleanup date')
            check(path.stat().st_size == record['bytes'] and digest(path) == record['sha256'], 'Cache changed after planning')
            path.unlink()
            journal.write(json.dumps({**record,'deleted_at_utc':now()},ensure_ascii=False) + '\n')
            deleted_count += 1
            deleted_bytes += record['bytes']
            if deleted_count % 2000 == 0:
                print(f'CLEANUP {deleted_count}/{len(candidates)} batches; bytes={deleted_bytes}', flush=True)
    # Remove only the now-empty selected daily folders, preserving every unrelated file/date.
    for day in sorted(eligible_dates):
        folder = days_root / day
        if folder.exists() and not any(folder.iterdir()):
            inside(folder, days_root).rmdir()
    check(all(not (project / r['path']).exists() for r in candidates), 'Some selected caches remain')
    check(digest(target) == manifest['merged_file_sha256'], 'Merged output changed during cleanup')
    check(digest(progress_path) == manifest['original_progress_sha256'], 'Original progress changed')
    result = {'completed_at_utc':now(), 'status':'complete', 'deleted_batch_files':deleted_count,
              'released_bytes':deleted_bytes, 'released_MiB':round(deleted_bytes/1024**2,2),
              'raw_cache_dates_cleaned':len({r['date'] for r in candidates}),
              'merged_and_daily_csv_retained':True, 'excluded_dates_and_recheck_evidence_retained':True,
              'original_download_progress_unchanged':True}
    save(base / 'cache_cleanup_summary.json', result)
    quality['cache_cleanup'] = 'complete_for_eligible_dates'
    quality['cache_cleanup_summary'] = 'cache_cleanup_summary.json'
    save(quality_path, quality)
    readme_path = base / 'README_最终数据.md'
    readme_text = readme_path.read_text(encoding='utf-8')
    old_note = '2026-07-02 旧试下载缺少 decision_time_local 列，按既定协议补上该元数据列；没有修改任何气象数值。'
    new_note = ('实际源 CSV 均已包含 decision_time_local 列，本次新增该字段的行数为 '
                + str(quality['decision_time_rows_added_from_existing_protocol'])
                + '；没有修改任何气象数值。')
    readme_path.write_text(readme_text.replace(old_note, new_note), encoding='utf-8')
    doc = project / 'docs/data/weather_nwp.md'
    text = doc.read_text(encoding='utf-8')
    note = '\n\n## 2026-10-26：435 天正式数据范围收尾\n\n经用户确认，原 443 天目标中的 8 个异常日从当前 EC 实验中排除。其余 435 天已合并为 `data_processed/weather_nwp/ecmwf_ifs/weather_hourly_long.csv.gz`，共 9,657,000 行，925 点、8 变量、逐小时，逐行及压缩文件全量读回核验通过。该范围整理完成，原始 443 天下载状态仍为 `complete=false`，不可称原 443 天全部补齐。\n\n合格日期的 JSON 批次缓存已在验证后清理，逐日 CSV、质量记录、异常日缓存及复查证据保留。数量与释放空间见同目录 `cache_cleanup_summary.json`；Excel 查看首日完整样本 `preview_2025-05-28.csv`。后续可直接读取最终压缩 CSV，不必重新下载。\n'
    if '## 2026-10-26：435 天正式数据范围收尾' not in text:
        doc.write_text(text + note, encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--action', choices=['consolidate','cleanup'], required=True)
    args = parser.parse_args()
    (consolidate if args.action == 'consolidate' else cleanup)(args.project_root)
