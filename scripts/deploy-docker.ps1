<#
.SYNOPSIS
  Build, deploy, inspect, or destroy the RTI local stack on Docker.

.DESCRIPTION
  Local development only. Manages the Docker Compose stack for RTI:
  - MongoDB 7 on port 27017
  - RTI Backend (Rust Axum API) on port 8081 (mapped to 8080 internal)
  - RTI Frontend (SvelteKit / Nginx) on port 3000 (mapped to 8080 internal)

  Actions:
    Build   - Build backend and frontend Docker images locally.
    Deploy  - Start/refresh the containers in detached mode (docker compose up -d).
    Status  - Show container health, ports, and running status (docker compose ps).
    Logs    - View recent container logs (docker compose logs --tail=50).
    Destroy - Stop and tear down all containers and local volumes. Requires -ConfirmDestroy.

.EXAMPLE
  .\scripts\deploy-docker.ps1 Build
  .\scripts\deploy-docker.ps1 Deploy
  .\scripts\deploy-docker.ps1 Status
  .\scripts\deploy-docker.ps1 Logs
  .\scripts\deploy-docker.ps1 Destroy -ConfirmDestroy
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('Build', 'Deploy', 'Up', 'Status', 'Logs', 'Destroy', 'Down')]
    [string]$Action,

    # Required to remove persistent data volumes on Destroy/Down
    [switch]$ConfirmDestroy
)

$ErrorActionPreference = 'Continue'
Set-StrictMode -Version Latest

$scriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
$repoRoot = Split-Path $scriptDir -Parent
Set-Location $repoRoot

function Assert-Docker {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw 'Docker CLI was not found on PATH. Start Docker Desktop and verify docker is available.'
    }
    cmd /c "docker info >nul 2>&1"
    if ($LASTEXITCODE -ne 0) {
        throw 'Docker daemon is not running or unreachable. Ensure Docker Desktop is started.'
    }
    Write-Host '[ok] Docker daemon reachable.' -ForegroundColor Green
}

Assert-Docker

switch ($Action) {
    'Build' {
        Write-Host 'Building local Docker images (backend & frontend)...' -ForegroundColor Cyan
        & docker compose build
        if ($LASTEXITCODE -ne 0) { throw 'Docker build failed.' }
        Write-Host '[ok] Local Docker images built successfully.' -ForegroundColor Green
    }
    { $_ -in 'Deploy', 'Up' } {
        Write-Host 'Deploying RTI local stack via Docker Compose...' -ForegroundColor Cyan
        & docker compose up -d
        if ($LASTEXITCODE -ne 0) { throw 'Docker compose up failed.' }
        Write-Host '[ok] RTI local stack running:' -ForegroundColor Green
        Write-Host '  - Frontend: http://localhost:3000' -ForegroundColor Yellow
        Write-Host '  - Backend:  http://localhost:8081' -ForegroundColor Yellow
        Write-Host '  - MongoDB:  localhost:27017' -ForegroundColor Yellow
    }
    'Status' {
        & docker compose ps
    }
    'Logs' {
        & docker compose logs --tail=50
    }
    { $_ -in 'Destroy', 'Down' } {
        if (-not $ConfirmDestroy) {
            Write-Host 'Stopping containers (volumes preserved). To destroy all volumes, pass -ConfirmDestroy.' -ForegroundColor Yellow
            & docker compose down
        } else {
            Write-Host 'Destroying all containers and local MongoDB volumes...' -ForegroundColor Red
            & docker compose down -v
            Write-Host '[ok] RTI local stack destroyed.' -ForegroundColor Green
        }
    }
}
