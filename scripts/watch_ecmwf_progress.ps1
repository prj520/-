param(
    [ValidateRange(1, 3600)]
    [int]$IntervalSeconds = 10,
    [int]$DownloadProcessId = 0
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$raw = Join-Path $root 'data_raw\weather_nwp\ecmwf_ifs'
$processed = Join-Path $root 'data_processed\weather_nwp\ecmwf_ifs\days'
$progressPath = Join-Path $raw 'download_progress.json'
$targetDays = (Get-Content -LiteralPath $progressPath -Raw | ConvertFrom-Json).target_days

while ($true) {
    $now = Get-Date
    $qualityFiles = @(Get-ChildItem -LiteralPath $processed -Filter 'quality_summary.json' -Recurse -File)
    $completeFiles = @($qualityFiles | Where-Object {
        Test-Path -LiteralPath (Join-Path $_.DirectoryName 'forecast_hourly.csv.gz')
    })
    $newDaysToday = @($completeFiles | Where-Object { $_.LastWriteTime.Date -eq $now.Date }).Count
    $batches = @(Get-ChildItem -LiteralPath (Join-Path $raw 'days') -Filter 'batch_*.json.gz' -Recurse -File)
    $newBatchesToday = @($batches | Where-Object { $_.LastWriteTime.Date -eq $now.Date }).Count
    $latest = $batches | Sort-Object LastWriteTime -Descending | Select-Object -First 1

    $processState = '未指定进程号；请看最近写入时间'
    if ($DownloadProcessId -gt 0) {
        $processState = if (Get-Process -Id $DownloadProcessId -ErrorAction SilentlyContinue) {
            "运行中 (PID $DownloadProcessId)"
        } else {
            "已结束 (PID $DownloadProcessId)"
        }
    }

    Clear-Host
    Write-Host "ECMWF 历史预报下载进度  |  $($now.ToString('yyyy-MM-dd HH:mm:ss'))"
    Write-Host "进程状态：$processState"
    Write-Host "完整日期：$($completeFiles.Count) / $targetDays（今天新增 $newDaysToday 天）"
    Write-Host "今天写入缓存批次：$newBatchesToday"
    if ($latest) {
        $currentDay = $latest.Directory.Name
        $dayBatches = @(Get-ChildItem -LiteralPath $latest.DirectoryName -Filter 'batch_*.json.gz' -File).Count
        $idle = [math]::Floor(($now - $latest.LastWriteTime).TotalMinutes)
        Write-Host "最近处理日期：$currentDay（$dayBatches / 47 批）"
        Write-Host "最近缓存写入：$($latest.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss'))（约 $idle 分钟前）"
    }
    Write-Host ''
    Write-Host '每 10 秒左右刷新；无新文件时可能在请求或等待限流，不能据此判断今日额度已用完。'
    Write-Host '按 Ctrl+C 关闭此监看窗口，不会停止下载进程。'
    Start-Sleep -Seconds $IntervalSeconds
}
