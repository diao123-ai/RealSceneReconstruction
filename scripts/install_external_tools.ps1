param(
  [string]$ProjectRoot = "D:\RealSceneReconstruction"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function New-Dir([string]$Path) {
  New-Item -ItemType Directory -Force -Path $Path | Out-Null
}

function Invoke-WithRetry([string]$Uri, [string]$OutFile) {
  $headers = @{ "User-Agent" = "RealSceneReconstruction-tool-installer"; "Accept" = "application/vnd.github+json" }
  for ($i = 1; $i -le 2; $i++) {
    try {
      Invoke-WebRequest -Uri $Uri -OutFile $OutFile -Headers $headers
      return
    } catch {
      if ($i -eq 2) { throw }
      Start-Sleep -Seconds 2
    }
  }
}

function Invoke-Json([string]$Uri) {
  $headers = @{ "User-Agent" = "RealSceneReconstruction-tool-installer"; "Accept" = "application/vnd.github+json" }
  return Invoke-RestMethod -Uri $Uri -Headers $headers
}

function Get-Sha256([string]$Path) {
  return (Get-FileHash -Algorithm SHA256 -Path $Path).Hash
}

function Get-FirstNonEmptyLine([string]$Text) {
  foreach ($line in ($Text -split "`r?`n")) {
    if ($line.Trim()) { return $line.Trim() }
  }
  return ""
}

function Test-ExecutableOutput([string]$Exe, [string[]]$Args, [string]$WorkDir) {
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $Exe
  foreach ($arg in $Args) { [void]$psi.ArgumentList.Add($arg) }
  $psi.WorkingDirectory = $WorkDir
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.UseShellExecute = $false
  $psi.CreateNoWindow = $true
  $envPath = $WorkDir + ";" + [System.Environment]::GetEnvironmentVariable("Path", "Process")
  $psi.Environment["PATH"] = $envPath
  $process = [System.Diagnostics.Process]::Start($psi)
  $stdout = $process.StandardOutput.ReadToEnd()
  $stderr = $process.StandardError.ReadToEnd()
  $process.WaitForExit(20000) | Out-Null
  if (-not $process.HasExited) {
    $process.Kill()
    return @{ ok = $false; exitCode = -1; output = "Timed out"; dllError = $false; cudaError = $false }
  }
  $output = ($stdout + "`n" + $stderr)
  $dllError = $output -match "dll|dynamic link library|side-by-side|VCRUNTIME|MSVCP"
  $cudaError = $output -match "cuda|cudart|nvcuda"
  $looksStarted = $output -match "Usage|Options|OpenMVS|COLMAP|ffmpeg|ffprobe|version|usage"
  return @{ ok = ($process.ExitCode -eq 0 -or $looksStarted) -and -not $dllError; exitCode = $process.ExitCode; output = $output; dllError = $dllError; cudaError = $cudaError }
}

function Find-BinWithFiles([string]$Root, [string[]]$Files) {
  $dirs = Get-ChildItem -Path $Root -Directory -Recurse -ErrorAction SilentlyContinue
  $dirs = @((Get-Item $Root)) + $dirs
  foreach ($dir in $dirs) {
    $ok = $true
    foreach ($file in $Files) {
      if (-not (Test-Path (Join-Path $dir.FullName $file))) { $ok = $false; break }
    }
    if ($ok) { return $dir.FullName }
  }
  return $null
}

function Install-FFmpeg {
  param([string]$Downloads, [string]$InstallDir, [string]$ReportDir)
  try {
    $release = Invoke-Json "https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/latest"
    $assets = @($release.assets) | Where-Object {
      $_.name -match "(win64|x64)" -and
      $_.name -match "gpl" -and
      $_.name -match "\.zip$" -and
      $_.name -notmatch "shared-dev|source|linux|mac|osx|arm|checksum|sha256"
    } | Sort-Object @{
      Expression = {
        if ($_.name -match "ffmpeg-master-latest-win64-gpl\.zip") { 0 }
        elseif ($_.name -match "win64-gpl\.zip") { 1 }
        else { 2 }
      }
    }, name
    $releaseName = $release.tag_name
  } catch {
    $_ | Out-File -Encoding utf8 -Append (Join-Path $ReportDir "github_api_fallback.log")
    $releaseName = "latest"
    $assets = @([pscustomobject]@{
      name = "ffmpeg-master-latest-win64-gpl.zip"
      browser_download_url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
    })
  }
  if (-not $assets -or $assets.Count -eq 0) {
    throw "No suitable FFmpeg Windows x64 GPL ZIP asset found in BtbN/FFmpeg-Builds latest release."
  }
  foreach ($asset in $assets) {
    $zipPath = Join-Path $Downloads $asset.name
    $extractTemp = Join-Path $Downloads ("ffmpeg_extract_" + [Guid]::NewGuid().ToString("N"))
    try {
      Invoke-WithRetry $asset.browser_download_url $zipPath
      $sha = Get-Sha256 $zipPath
      New-Dir $extractTemp
      Expand-Archive -Path $zipPath -DestinationPath $extractTemp -Force
      $bin = Find-BinWithFiles $extractTemp @("ffmpeg.exe", "ffprobe.exe")
      if (-not $bin) { Remove-Item $extractTemp -Recurse -Force; continue }
      if (Test-Path $InstallDir) { Remove-Item $InstallDir -Recurse -Force }
      New-Dir (Join-Path $InstallDir "bin")
      Copy-Item -Path (Join-Path $bin "*") -Destination (Join-Path $InstallDir "bin") -Recurse -Force
      Remove-Item $extractTemp -Recurse -Force
      $ffmpeg = Join-Path $InstallDir "bin\ffmpeg.exe"
      $ffprobe = Join-Path $InstallDir "bin\ffprobe.exe"
      $ffmpegTest = Test-ExecutableOutput $ffmpeg @("-version") (Split-Path $ffmpeg)
      $ffprobeTest = Test-ExecutableOutput $ffprobe @("-version") (Split-Path $ffprobe)
      $ffmpegTest.output | Out-File -Encoding utf8 (Join-Path $ReportDir "ffmpeg_version.txt")
      $ffprobeTest.output | Out-File -Encoding utf8 (Join-Path $ReportDir "ffprobe_version.txt")
      if (-not $ffmpegTest.ok -or -not $ffprobeTest.ok) { throw "FFmpeg or ffprobe failed to start." }
      return @{
        ok = $true; source = $asset.browser_download_url; release = $releaseName; zip = $zipPath; sha256 = $sha;
        ffmpeg = $ffmpeg; ffprobe = $ffprobe; ffmpegVersion = (Get-FirstNonEmptyLine $ffmpegTest.output); ffprobeVersion = (Get-FirstNonEmptyLine $ffprobeTest.output)
      }
    } catch {
      $_ | Out-File -Encoding utf8 -Append (Join-Path $ReportDir "ffmpeg_errors.log")
      if (Test-Path $extractTemp) { Remove-Item $extractTemp -Recurse -Force }
      if (Test-Path $InstallDir) { Remove-Item $InstallDir -Recurse -Force }
    }
  }
  throw "All FFmpeg candidate assets failed validation."
}

function Select-OpenMVSAssets($Release) {
  $assets = @($Release.assets) | Where-Object {
    $_.name -match "(win|windows)" -and
    $_.name -match "(x64|win64|amd64)" -and
    $_.name -match "\.zip$" -and
    $_.name -notmatch "source|linux|mac|osx|arm|debug|docker"
  }
  $cuda = @($assets | Where-Object { $_.name -match "cuda|cu[0-9]" } | Sort-Object name)
  $cpu = @($assets | Where-Object { $_.name -notmatch "cuda|cu[0-9]" } | Sort-Object name)
  return @($cuda + $cpu)
}

function Get-OpenMVSRelease {
  param([string]$ReportDir)
  try {
    $releases = Invoke-Json "https://api.github.com/repos/cdcseacave/openMVS/releases?per_page=20"
    return @($releases | Where-Object { -not $_.draft -and -not $_.prerelease } | Select-Object -First 1)
  } catch {
    $_ | Out-File -Encoding utf8 -Append (Join-Path $ReportDir "github_api_fallback.log")
    $page = Invoke-WebRequest -Headers @{ "User-Agent" = "RealSceneReconstruction-tool-installer" } -Uri "https://github.com/cdcseacave/openMVS/releases/latest"
    $latestUrl = $page.BaseResponse.ResponseUri.AbsoluteUri
    $tag = Split-Path $latestUrl -Leaf
    $content = (Invoke-WebRequest -Headers @{ "User-Agent" = "RealSceneReconstruction-tool-installer" } -Uri $latestUrl).Content
    $matches = [regex]::Matches($content, 'href="(/cdcseacave/openMVS/releases/download/[^"]+)"')
    $assets = @()
    foreach ($match in $matches) {
      $href = $match.Groups[1].Value -replace "&amp;", "&"
      $name = Split-Path $href -Leaf
      $assets += [pscustomobject]@{ name = $name; browser_download_url = "https://github.com$href" }
    }
    return [pscustomobject]@{ tag_name = $tag; html_url = $latestUrl; assets = $assets; draft = $false; prerelease = $false }
  }
}

function Install-OpenMVS {
  param([string]$Downloads, [string]$InstallDir, [string]$ReportDir)
  $release = Get-OpenMVSRelease $ReportDir
  if (-not $release) { throw "No official non-prerelease OpenMVS release found." }
  $assets = Select-OpenMVSAssets $release
  if (-not $assets -or $assets.Count -eq 0) {
    $names = (@($release.assets) | ForEach-Object { $_.name }) -join "`n"
    "Release: $($release.html_url)`nAssets:`n$names" | Out-File -Encoding utf8 (Join-Path $ReportDir "openmvs_no_binary_assets.log")
    return @{ ok = $false; release = $release.tag_name; source = $release.html_url; reason = "No official Windows x64 binary asset found in the latest formal OpenMVS release." }
  }
  foreach ($asset in $assets) {
    $zipPath = Join-Path $Downloads $asset.name
    $extractTemp = Join-Path $Downloads ("openmvs_extract_" + [Guid]::NewGuid().ToString("N"))
    try {
      Invoke-WithRetry $asset.browser_download_url $zipPath
      $sha = Get-Sha256 $zipPath
      New-Dir $extractTemp
      Expand-Archive -Path $zipPath -DestinationPath $extractTemp -Force
      $core = @("InterfaceCOLMAP.exe", "DensifyPointCloud.exe", "ReconstructMesh.exe", "RefineMesh.exe", "TextureMesh.exe")
      $bin = Find-BinWithFiles $extractTemp $core
      if (-not $bin) { throw "OpenMVS core executables not found after extraction." }
      if (Test-Path $InstallDir) { Remove-Item $InstallDir -Recurse -Force }
      Copy-Item -Path $extractTemp -Destination $InstallDir -Recurse -Force
      $installedBin = Find-BinWithFiles $InstallDir $core
      Remove-Item $extractTemp -Recurse -Force
      $checks = @{}
      foreach ($exeName in $core) {
        $exe = Join-Path $installedBin $exeName
        $check = Test-ExecutableOutput $exe @("--help") $installedBin
        $checks[$exeName] = $check
        $check.output | Out-File -Encoding utf8 (Join-Path $ReportDir ($exeName + ".help.txt"))
        if (-not $check.ok) { throw "$exeName failed to start. DLL error=$($check.dllError) CUDA error=$($check.cudaError)" }
      }
      return @{ ok = $true; source = $asset.browser_download_url; release = $release.tag_name; zip = $zipPath; sha256 = $sha; bin = $installedBin; checks = $checks; cuda = ($asset.name -match "cuda|cu[0-9]") }
    } catch {
      $_ | Out-File -Encoding utf8 -Append (Join-Path $ReportDir "openmvs_errors.log")
      if (Test-Path $extractTemp) { Remove-Item $extractTemp -Recurse -Force }
      if (Test-Path $InstallDir) { Remove-Item $InstallDir -Recurse -Force }
    }
  }
  throw "All OpenMVS candidate assets failed validation."
}

function Update-YamlTools {
  param([string]$DefaultYaml, [string]$SceneYaml, $FFmpeg, $OpenMVS)
  Copy-Item $DefaultYaml "$DefaultYaml.before_tool_install" -Force
  Copy-Item $SceneYaml "$SceneYaml.before_tool_install" -Force
  $lines = Get-Content $DefaultYaml
  $out = New-Object System.Collections.Generic.List[string]
  $inTools = $false
  foreach ($line in $lines) {
    if ($line -match "^tools:\s*$") { $inTools = $true; $out.Add($line); continue }
    if ($line -match "^[A-Za-z_]+:\s*$" -and $line -notmatch "^tools:\s*$") { $inTools = $false }
    if ($inTools -and $line -match "^\s*ffmpeg:") { $out.Add("  ffmpeg: " + ($FFmpeg.ffmpeg -replace "\\","/")); continue }
    if ($inTools -and $line -match "^\s*ffprobe:") { $out.Add("  ffprobe: " + ($FFmpeg.ffprobe -replace "\\","/")); continue }
    if ($inTools -and $line -match "^\s*colmap:") { $out.Add("  colmap: D:/colmap/colmap-x64-windows-cuda/colmap.BAT"); continue }
    if ($inTools -and $line -match "^\s*openmvs_bin_dir:") {
      if ($OpenMVS.ok) { $out.Add("  openmvs_bin_dir: " + ($OpenMVS.bin -replace "\\","/")) } else { $out.Add($line) }
      continue
    }
    $out.Add($line)
  }
  Set-Content -Encoding utf8 $DefaultYaml $out
}

$root = (Resolve-Path $ProjectRoot).Path
$external = Join-Path $root "external_tools"
$downloads = Join-Path $external "downloads"
$ffmpegDir = Join-Path $external "ffmpeg"
$openmvsDir = Join-Path $external "openmvs"
$reportDir = Join-Path $external "install_report"
New-Dir $downloads
New-Dir $ffmpegDir
New-Dir $openmvsDir
New-Dir $reportDir

$start = Get-Date
$os = Get-CimInstance Win32_OperatingSystem
$gpu = try { (& nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1) } catch { "" }
$errors = New-Object System.Collections.Generic.List[string]

$ffmpegResult = $null
$openmvsResult = $null
try { $ffmpegResult = Install-FFmpeg $downloads $ffmpegDir $reportDir } catch { $errors.Add("FFmpeg: $($_.Exception.Message)") }
try { $openmvsResult = Install-OpenMVS $downloads $openmvsDir $reportDir } catch { $errors.Add("OpenMVS: $($_.Exception.Message)") }

if ($ffmpegResult -and $ffmpegResult.ok) {
  if (-not $openmvsResult) { $openmvsResult = @{ ok = $false } }
  Update-YamlTools (Join-Path $root "config\default.yaml") (Join-Path $root "config\scene01.yaml") $ffmpegResult $openmvsResult
}

$report = @()
$report += "# External Tools Installation Report"
$report += ""
$report += "- Date: $($start.ToString("yyyy-MM-dd HH:mm:ss"))"
$report += "- OS: $($os.Caption) $($os.Version)"
$report += "- GPU: $gpu"
$report += ""
$report += "## FFmpeg"
if ($ffmpegResult -and $ffmpegResult.ok) {
  $report += "- Source: $($ffmpegResult.source)"
  $report += "- Release/build: $($ffmpegResult.release)"
  $report += "- Archive: $([IO.Path]::GetFileName($ffmpegResult.zip))"
  $report += "- SHA256: $($ffmpegResult.sha256)"
  $report += "- ffmpeg.exe: $($ffmpegResult.ffmpeg)"
  $report += "- ffprobe.exe: $($ffmpegResult.ffprobe)"
  $report += "- Version: $($ffmpegResult.ffmpegVersion)"
} else {
  $report += "- Status: failed"
}
$report += ""
$report += "## OpenMVS"
if ($openmvsResult -and $openmvsResult.ok) {
  $report += "- Source: $($openmvsResult.source)"
  $report += "- Version: $($openmvsResult.release)"
  $report += "- Archive: $([IO.Path]::GetFileName($openmvsResult.zip))"
  $report += "- SHA256: $($openmvsResult.sha256)"
  $report += "- CUDA package: $($openmvsResult.cuda)"
  $report += "- Bin directory: $($openmvsResult.bin)"
  foreach ($key in $openmvsResult.checks.Keys) { $report += "- $key`: ok=$($openmvsResult.checks[$key].ok), exit=$($openmvsResult.checks[$key].exitCode)" }
} elseif ($openmvsResult) {
  $report += "- Status: failed"
  $report += "- Source: $($openmvsResult.source)"
  $report += "- Version: $($openmvsResult.release)"
  $report += "- Reason: $($openmvsResult.reason)"
} else {
  $report += "- Status: failed"
}
$report += ""
$report += "## Configuration"
$report += "- Backups: config/default.yaml.before_tool_install, config/scene01.yaml.before_tool_install"
$report += "- Updated: config/default.yaml when tool validation succeeded"
$report += ""
$report += "## Remaining Optional Tools"
$report += "- Blender: not installed by request"
$report += ""
$report += "## Errors"
if ($errors.Count -eq 0) { $report += "- None" } else { foreach ($e in $errors) { $report += "- $e" } }
$report += ""
$report += "## Next Video Path"
$report += "D:\RealSceneReconstruction\input\videos\scene01.mp4"
$report += ""
$report += "## Run After Adding Video"
$report += "python scripts\run_pipeline.py --config config\scene01.yaml --stage all"
$report | Out-File -Encoding utf8 (Join-Path $reportDir "external_tools_installation.md")

if (-not ($ffmpegResult -and $ffmpegResult.ok)) { exit 1 }
if (-not ($openmvsResult -and $openmvsResult.ok)) { exit 2 }
exit 0
