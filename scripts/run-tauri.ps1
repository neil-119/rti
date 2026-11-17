<#
.SYNOPSIS
Builds and runs the Tauri Desktop Runner.

.DESCRIPTION
This script automatically injects the MSYS2 UCRT64 bin directory into the PATH
so that GNU tools (like dlltool.exe) are available during the cargo build,
bypassing the MSVC linking errors.

.EXAMPLE
.\scripts\run-tauri.ps1
.\scripts\run-tauri.ps1 -Headless
.\scripts\run-tauri.ps1 --headless
#>

[CmdletBinding()]
param (
    [switch]$Headless,
    [switch]$AutoUnloadModels,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AdditionalArgs
)

$ErrorActionPreference = 'Stop'

Write-Host "Configuring MSYS2 GNU toolchain path..." -ForegroundColor Cyan

# Ensure MSYS2 UCRT64 bin is in PATH for dlltool
$MsysPath = "C:\msys64\ucrt64\bin"
if (Test-Path $MsysPath) {
    if ($env:PATH -notlike "*$MsysPath*") {
        $env:PATH += ";$MsysPath"
        Write-Host "Added $MsysPath to PATH." -ForegroundColor Green
    }
} else {
    Write-Warning "Could not find $MsysPath. Ensure MSYS2 is installed if the GNU toolchain is active."
}

# Ensure the GNU toolchain is default
Write-Host "Setting rustup default to stable-x86_64-pc-windows-gnu..." -ForegroundColor Cyan
rustup default stable-x86_64-pc-windows-gnu

Write-Host "Setting environment variables..." -ForegroundColor Cyan
$env:RTI_BACKEND_URL = "http://127.0.0.1:8081"
$env:RTI_TOKEN_URL = "http://127.0.0.1:8081/auth/token"
$env:RTI_FIREBASE_PROJECT_ID = "rti-app-f76da"
$env:RTI_FIREBASE_AUTH_DOMAIN = "rti-app-f76da.firebaseapp.com"
$env:RTI_FIREBASE_API_KEY = "AIzaSyC2p-g2XzY3Uo6fVWzWKWyMLWjUMJ-kKuk"
$env:RTI_MODELS_DIR = "$PSScriptRoot\..\models"

if ($AutoUnloadModels) {
    $env:RTI_AUTO_UNLOAD_MODELS = "true"
}

$cargoArgs = @("run", "--release", "--manifest-path", "runner/src-tauri/Cargo.toml")
$appArgs = @()

if ($Headless) {
    $appArgs += "--headless"
}
if ($AutoUnloadModels) {
    $appArgs += "--auto-unload-models"
}
if ($AdditionalArgs) {
    foreach ($arg in $AdditionalArgs) {
        if ($arg -eq "--headless" -or $arg -eq "-headless") {
            if (-not ($appArgs -contains "--headless")) {
                $appArgs += "--headless"
            }
        } else {
            $appArgs += $arg
        }
    }
}

if ($appArgs.Count -gt 0) {
    Write-Host "Starting Tauri Runner with arguments: $($appArgs -join ' ')..." -ForegroundColor Cyan
    cargo @cargoArgs -- @appArgs
} else {
    Write-Host "Starting Tauri Runner..." -ForegroundColor Cyan
    cargo @cargoArgs
}
