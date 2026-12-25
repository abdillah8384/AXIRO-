<#
.SYNOPSIS
    AXIRO Studio Windows-Only Installer Compiler (.exe NSIS & .msi WiX)
.DESCRIPTION
    Mengompilasi AXIRO Studio v1.0.1 khusus platform Windows x64 menjadi:
      1. Setup Executable (.exe via NSIS)
      2. Microsoft Installer (.msi via WiX)
      3. Portable CLI (axiro.exe)
    Semua hasil akhir otomatis disalin ke folder `dist-windows\`.
.EXAMPLE
    .\build-windows-installer.ps1
    .\build-windows-installer.ps1 -Target exe
    .\build-windows-installer.ps1 -Target msi
    .\build-windows-installer.ps1 -Mode native -IncludeJit
    .\build-windows-installer.ps1 -IncludeCuda
#>

param(
    [ValidateSet("both", "exe", "msi")]
    [string]$Target = "both",

    [ValidateSet("portable", "native")]
    [string]$Mode = "portable",

    [switch]$IncludeCuda,
    [switch]$IncludeJit,
    [switch]$SkipCli
)

$ErrorActionPreference = "Stop"

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  AXIRO Studio v1.0.1 - Windows-Only Installer Compiler" -ForegroundColor Cyan
Write-Host "  Targets: NSIS (.exe) & WiX (.msi) | Platform: Windows x64" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan

# 1. Pastikan Cargo/Rust masuk PATH sesi ini
$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if (Test-Path $cargoBin) {
    if ($env:PATH -notlike "*$cargoBin*") {
        $env:PATH = "$cargoBin;$env:PATH"
    }
}

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Rust/Cargo tidak ditemukan." -ForegroundColor Red
    Write-Host "Instal Rust terlebih dahulu dengan:" -ForegroundColor Yellow
    Write-Host "  winget install --id Rustlang.Rustup -e" -ForegroundColor White
    Write-Host "Lalu tutup & buka ulang PowerShell dan jalankan skrip ini lagi." -ForegroundColor Yellow
    exit 1
}

Write-Host "[1/5] Rust & Cargo terdeteksi:" -ForegroundColor Green
rustc --version
cargo --version

# 2. Pastikan target x86_64-pc-windows-msvc aktif
Write-Host "`n[2/5] Memastikan target Windows MSVC (x86_64-pc-windows-msvc)..." -ForegroundColor Green
if (Get-Command rustup -ErrorAction SilentlyContinue) {
    rustup target add x86_64-pc-windows-msvc | Out-Null
}

# 3. Pastikan Tauri CLI v2 terpasang
Write-Host "[3/5] Memeriksa Tauri CLI v2..." -ForegroundColor Green
$tauriVer = $null
try {
    $tauriVer = & cargo tauri --version 2>$null
} catch {
    $tauriVer = $null
}

if (-not $tauriVer) {
    Write-Host "Tauri CLI belum terpasang. Memasang tauri-cli v2 (sekali saja)..." -ForegroundColor Yellow
    cargo install tauri-cli --version "^2.0.0" --locked
    if ($LASTEXITCODE -ne 0) {
        cargo install tauri-cli --version "^2.0.0"
    }
} else {
    Write-Host "Terpasang: $tauriVer" -ForegroundColor Gray
}

# 4. Atur flag kompilasi Windows-only
$rootDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$langDir   = Join-Path $rootDir "axiro-lang"
$studioDir = Join-Path $rootDir "axiro-studio"
$distDir   = Join-Path $rootDir "dist-windows"

# Hapus tanda read-only: Tauri menyalinnya ke hasil build, lalu build berikutnya gagal "Access is denied"
foreach ($name in @("axiro-lang", "axiro-studio", "crates", "dist-windows")) {
    $dir = Join-Path $rootDir $name
    if (Test-Path $dir) { & attrib.exe -R (Join-Path $dir "*") /S | Out-Null }
}
& attrib.exe -R (Join-Path $rootDir "*") | Out-Null

if ($Mode -eq "native") {
    Write-Host "`n[Mode: NATIVE] Mengaktifkan -C target-cpu=native (tercepat di PC ini)." -ForegroundColor Yellow
    $env:RUSTFLAGS = "-C target-cpu=native"
} else {
    Write-Host "`n[Mode: PORTABLE] Kompilasi x64 standar agar kompatibel di semua PC Windows 10/11." -ForegroundColor Gray
    Remove-Item Env:\RUSTFLAGS -ErrorAction SilentlyContinue
}

$features = @()
if ($IncludeCuda) { $features += "cuda" }
if ($IncludeJit)  { $features += "jit" }

# Opsional: Build CLI axiro.exe
if (-not $SkipCli) {
    Write-Host "`n[4/5] Mengompilasi AXIRO CLI (axiro.exe)..." -ForegroundColor Green
    Push-Location $langDir
    $cliArgs = @("build", "--release", "--target", "x86_64-pc-windows-msvc")
    if ($features.Count -gt 0) {
        $cliArgs += @("--features", ($features -join ","))
    }
    & cargo @cliArgs
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "Gagal kompilasi axiro.exe CLI." }
    Pop-Location
}

# 5. Kompilasi AXIRO Studio Windows Installer (.exe NSIS & .msi WiX)
Write-Host "`n[5/5] Mengompilasi AXIRO Studio Windows Installer ($Target)..." -ForegroundColor Green
Push-Location $studioDir

$bundlesArg = switch ($Target) {
    "exe"  { "nsis" }
    "msi"  { "msi" }
    "both" { "nsis,msi" }
}

$tauriArgs = @("tauri", "build", "--target", "x86_64-pc-windows-msvc", "--bundles", $bundlesArg)
if ($features.Count -gt 0) {
    $tauriArgs += @("--features", ($features -join ","))
}

Write-Host "Menjalankan: cargo $($tauriArgs -join ' ')" -ForegroundColor DarkCyan
& cargo @tauriArgs
if ($LASTEXITCODE -ne 0) {
    Pop-Location
    throw "Kompilasi installer Windows gagal. Lihat baris 'error:' di atas untuk penyebabnya."
}
Pop-Location

# Kumpulkan semua hasil build ke folder dist-windows/
New-Item -ItemType Directory -Force -Path $distDir | Out-Null

$bundleBase = Join-Path $studioDir "src-tauri\target\x86_64-pc-windows-msvc\release\bundle"
$copied = @()

foreach ($sub in @("nsis", "msi")) {
    $subPath = Join-Path $bundleBase $sub
    if (Test-Path $subPath) {
        Get-ChildItem -Path $subPath -File | Where-Object { $_.Extension -in @(".exe", ".msi") } | ForEach-Object {
            $dst = Join-Path $distDir $_.Name
            Copy-Item $_.FullName $dst -Force
            $copied += $dst
        }
    }
}

$cliExe = Join-Path $langDir "target\x86_64-pc-windows-msvc\release\axiro.exe"
if (Test-Path $cliExe) {
    $dstCli = Join-Path $distDir "axiro-cli.exe"
    Copy-Item $cliExe $dstCli -Force
    $copied += $dstCli
}

$portableStudioExe = Join-Path $studioDir "src-tauri\target\x86_64-pc-windows-msvc\release\axiro-studio.exe"
if (Test-Path $portableStudioExe) {
    $dstPortable = Join-Path $distDir "AXIRO-Studio-Portable.exe"
    Copy-Item $portableStudioExe $dstPortable -Force
    $copied += $dstPortable
}

# Include MIT LICENSE, third-party notices, and editable 3D simulations folder
Copy-Item (Join-Path $rootDir "LICENSE") $distDir -Force
Copy-Item (Join-Path $rootDir "THIRD_PARTY_LICENSES.txt") $distDir -Force
$simSrc = Join-Path $rootDir "simulations_3d"
$simDst = Join-Path $distDir "simulations_3d"
if (Test-Path $simSrc) { New-Item -ItemType Directory -Force -Path $simDst | Out-Null; Copy-Item (Join-Path $simSrc "*") $simDst -Recurse -Force }

Write-Host "`n==============================================================" -ForegroundColor Green
Write-Host "  BUILD SELESAI! Installer Windows siap di: $distDir" -ForegroundColor Green
Write-Host "==============================================================" -ForegroundColor Green
foreach ($item in $copied) {
    $sizeMB = [math]::Round((Get-Item $item).Length / 1MB, 2)
    Write-Host "  -> $(Split-Path $item -Leaf) ($sizeMB MB)" -ForegroundColor White
}

# Buka folder hasil di Windows Explorer
Start-Process explorer.exe $distDir
