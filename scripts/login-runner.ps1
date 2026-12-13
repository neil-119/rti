<#
.SYNOPSIS
Launches CLI browser login for the RTI Runner.

.DESCRIPTION
Starts the runner CLI login process, outputting the URL to authenticate via
browser or mobile phone, listening on 0.0.0.0:13337.

.EXAMPLE
.\scripts\login-runner.ps1
#>

[CmdletBinding()]
param (
    [string]$LanIp = "127.0.0.1",
    [int]$TimeoutSecs = 3600
)

$ErrorActionPreference = 'Stop'

$env:RTI_BACKEND_URL = "http://${LanIp}:8081"
$env:RTI_FRONTEND_URL = "http://${LanIp}:3000"
$env:RTI_RUNNER_CALLBACK_URL = "http://${LanIp}:13337/auth/callback"
# Set RTI_FIREBASE_PROJECT_ID, RTI_FIREBASE_AUTH_DOMAIN, RTI_FIREBASE_API_KEY in your environment if using Firebase auth.
$env:RTI_MODELS_DIR = "$PSScriptRoot\..\models"
$env:RTI_LOGIN_TIMEOUT_SECS = "$TimeoutSecs"

$binary = "$PSScriptRoot\..\runner\src-tauri\target\release\rti-runner.exe"
if (-not (Test-Path $binary)) {
    $binary = "$PSScriptRoot\..\runner\src-tauri\target\debug\rti-runner.exe"
}

Write-Host "Starting Runner CLI login listener on port 13337..." -ForegroundColor Cyan
& $binary login
