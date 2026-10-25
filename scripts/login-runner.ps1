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
    [string]$LanIp = "192.168.90.108",
    [int]$TimeoutSecs = 3600
)

$ErrorActionPreference = 'Stop'

$env:RTI_BACKEND_URL = "http://${LanIp}:8081"
$env:RTI_FRONTEND_URL = "http://${LanIp}:3000"
$env:RTI_RUNNER_CALLBACK_URL = "http://${LanIp}:13337/auth/callback"
$env:RTI_FIREBASE_PROJECT_ID = "rti-app-f76da"
$env:RTI_FIREBASE_AUTH_DOMAIN = "rti-app-f76da.firebaseapp.com"
$env:RTI_FIREBASE_API_KEY = "AIzaSyC2p-g2XzY3Uo6fVWzWKWyMLWjUMJ-kKuk"
$env:RTI_MODELS_DIR = "$PSScriptRoot\..\models"
$env:RTI_LOGIN_TIMEOUT_SECS = "$TimeoutSecs"

$binary = "$PSScriptRoot\..\runner\src-tauri\target\release\rti-runner.exe"
if (-not (Test-Path $binary)) {
    $binary = "$PSScriptRoot\..\runner\src-tauri\target\debug\rti-runner.exe"
}

Write-Host "Starting Runner CLI login listener on port 13337..." -ForegroundColor Cyan
& $binary login
