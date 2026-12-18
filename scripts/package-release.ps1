$ErrorActionPreference = "Stop"

$CargoToml = Get-Content -Raw "Cargo.toml"
$VersionMatch = [regex]::Match($CargoToml, '(?m)^\s*version\s*=\s*"([^"]+)"')
if (-not $VersionMatch.Success) {
    throw "Could not extract workspace version from Cargo.toml"
}
$Version = $VersionMatch.Groups[1].Value
$TargetArch = "windows-x86_64"
$OutRoot = Join-Path (Get-Location) "build-release"
$BundleDir = Join-Path $OutRoot "jxvgpu-$Version-$TargetArch"

Write-Host "Building release CLI and C ABI shared library (v$Version)..."
cargo build --release -p jxvgpu-cli -p jxvgpu-api

if (Test-Path $BundleDir) { Remove-Item -Recurse -Force $BundleDir }
New-Item -ItemType Directory -Force -Path "$BundleDir\bin", "$BundleDir\lib", "$BundleDir\include\c", "$BundleDir\include\cpp", "$BundleDir\python", "$BundleDir\docs" | Out-Null

Copy-Item "target\release\jxvgpu.exe" "$BundleDir\bin\"
Copy-Item "target\release\jxvgpu_api.dll" "$BundleDir\lib\"
if (Test-Path "target\release\jxvgpu_api.dll.lib") {
    Copy-Item "target\release\jxvgpu_api.dll.lib" "$BundleDir\lib\"
}
Copy-Item "bindings\c\jxvgpu.h" "$BundleDir\include\c\"
Copy-Item "bindings\cpp\jxvgpu.hpp" "$BundleDir\include\cpp\"
Copy-Item "bindings\python\jxvgpu.py", "bindings\python\pyproject.toml" "$BundleDir\python\"
Copy-Item "README.md", "LICENSE", "SECURITY.md", "API_REFERENCE.md", "INSTALLATION.md", "COMPATIBILITY.md", "PRODUCTION_READINESS.md", "PERFORMANCE.md", "CHANGELOG.md" "$BundleDir\docs\"

# Generate dependency SBOM manifest from Cargo.lock
Copy-Item "Cargo.lock" "$BundleDir\SBOM-Cargo.lock"

$ZipPath = Join-Path $OutRoot "jxvgpu-$Version-$TargetArch.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path "$BundleDir\*" -DestinationPath $ZipPath

$Hash = (Get-FileHash -Algorithm SHA256 -Path $ZipPath).Hash.ToLower()
$FileName = Split-Path $ZipPath -Leaf
[System.IO.File]::WriteAllText(
  (Join-Path $OutRoot "SHA256SUMS.txt"),
  "$Hash  $FileName`n",
  (New-Object System.Text.UTF8Encoding($false))
)

Write-Host "Created portable release archive: $ZipPath"
Write-Host "SHA-256: $Hash  $FileName"
