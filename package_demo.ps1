$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# Review these files for personal information and obtain permission before sharing.
$files = @('outputs/analytics/summary.json','outputs/analytics/occupancy.png','outputs/analytics/object_counts.png','outputs/analytics/confidence.png','outputs/evaluation/evaluation_summary.json','outputs/evaluation/forkast_confusion_matrix.png','outputs/llm/ai_insights.json','outputs/llm/restaurant_report.txt')
$stage = Join-Path ([System.IO.Path]::GetTempPath()) ('forkast-demo-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $stage | Out-Null
try {
  foreach ($file in $files) {
    if (Test-Path -LiteralPath $file -PathType Leaf) {
      $dest = Join-Path $stage $file
      New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
      Copy-Item -LiteralPath $file -Destination $dest
    } else { Write-Warning "Missing: $file" }
  }
  if (-not (Test-Path (Join-Path $stage 'outputs'))) { throw 'No demo outputs found.' }
  Compress-Archive -Path (Join-Path $stage 'outputs') -DestinationPath (Join-Path $PSScriptRoot 'forkast-demo.zip') -Force
  Write-Host 'Created forkast-demo.zip. Review before sharing. Extract into Forkast root.'
} finally { Remove-Item -LiteralPath $stage -Recurse -Force }
