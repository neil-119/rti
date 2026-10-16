<#
.SYNOPSIS
  Build, deploy, test, inspect, or destroy the RTI local stack on Rancher Desktop.

.DESCRIPTION
  Local development only. Uses `rdctl shell` to run `kubectl` and Docker in
  the Rancher Desktop VM. Its K3s node uses the in-VM Docker daemon
  (`DOCKER_HOST=unix:///run/docker.sock`, runtime `docker://`), so custom
  images are built there and pods run with `imagePullPolicy: Never`. No host
  Docker Desktop, AKS, or insecure TLS is used.

  The cluster guard does not trust the Kubernetes context name. It verifies the
  in-VM Kubernetes API server URL is exactly `https://127.0.0.1:6443` via the
  bundled `kubectl`, refusing anything else. `rdctl info` is used only as the
  Rancher Desktop availability check.

  Actions:
    Build   - Build rti/frontend:local, rti/backend:local, and rti/e2e:local.
    Deploy  - Create/refresh the rti namespace and apply deploy/00-03 (idempotent).
    Test    - Run the in-cluster E2E Job (deploy/04-e2e-job.yaml) against the
              deployed backend with local-only test auth.
    Status  - Show the rti namespace, workloads, and local images.
    Destroy - Delete the rti namespace. Requires -ConfirmDestroy.

.EXAMPLE
  .\scripts\deploy-rancher.ps1 Build
  .\scripts\deploy-rancher.ps1 Deploy
  .\scripts\deploy-rancher.ps1 Test
  .\scripts\deploy-rancher.ps1 Status
  .\scripts\deploy-rancher.ps1 Destroy -ConfirmDestroy
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('Build', 'Deploy', 'Test', 'Status', 'Destroy')]
    [string]$Action,

    # Required to actually delete the rti namespace (destructive, irreversible).
    [switch]$ConfirmDestroy,

    # Repository root on the host. Defaults to the parent of this script.
    [string]$RepoRoot,

    # Optional explicit repository root inside the Rancher Desktop VM (POSIX
    # path). Derived from -RepoRoot as /mnt/<drive>/<path> by default.
    [string]$VmRepoRoot
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ([string]::IsNullOrWhiteSpace($RepoRoot)) { $scriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }; $RepoRoot = Split-Path $scriptDir -Parent }

function Resolve-HostRepoRoot {
    # Resolve -RepoRoot to an absolute host filesystem path and fail clearly if
    # any required host directory/file is absent. VmRepoRoot remains the only
    # VM-path override.
    param([string]$Root)
    if ([string]::IsNullOrWhiteSpace($Root)) {
        throw 'RepoRoot must not be empty.'
    }
    $resolved = [System.IO.Path]::GetFullPath($Root)
    $required = @(
        (Join-Path $resolved 'deploy'),
        (Join-Path $resolved 'frontend'),
        (Join-Path $resolved 'backend'),
        (Join-Path $resolved 'deploy/e2e.Dockerfile'),
        (Join-Path $resolved 'deploy/e2e.mjs'),
        (Join-Path $resolved 'deploy/04-e2e-job.yaml'),
        (Join-Path $resolved 'backend/Dockerfile'),
        (Join-Path $resolved 'frontend/Dockerfile')
    )
    foreach ($p in $required) {
        if (-not (Test-Path -LiteralPath $p)) {
            throw "Refusing to continue: required host path is missing: $p. Confirm -RepoRoot points at the repository root on the host."
        }
    }
    Write-Host "[ok] Host repo root verified: $resolved"
    return $resolved
}

$RepoRoot = Resolve-HostRepoRoot -Root $RepoRoot
$deployDir = Join-Path $RepoRoot 'deploy'
$localImages = @('rti/frontend:local', 'rti/backend:local', 'rti/e2e:local')
$allowedImages = @('rti/frontend:local', 'rti/backend:local', 'rti/e2e:local', 'mongo:7')

function ConvertTo-VmPath {
    <#
    .SYNOPSIS
      Convert a Windows repository root to a POSIX path visible inside the
      Rancher Desktop VM (e.g. C:\repos\rti -> /mnt/c/repos/rti).
    #>
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) {
        throw 'RepoRoot must not be empty.'
    }
    if ($Path.StartsWith('/')) {
        # Already a POSIX path; pass it through unchanged.
        return $Path.TrimEnd('/')
    }
    $driveMatch = [regex]::Match($Path, '^([A-Za-z]):')
    if (-not $driveMatch.Success) {
        throw "Cannot convert '$Path' to a Rancher Desktop VM path. Pass -VmRepoRoot to set the VM path explicitly."
    }
    $drive = $driveMatch.Groups[1].Value.ToLowerInvariant()
    $rest = ($Path -replace '^[A-Za-z]:', '') -replace '\\', '/'
    return "/mnt/$drive$rest"
}

$vmRepo = $VmRepoRoot
if ([string]::IsNullOrWhiteSpace($vmRepo)) {
    $vmRepo = ConvertTo-VmPath -Path $RepoRoot
}
$vmFrontend = "$vmRepo/frontend"
$vmDeploy = "$vmRepo/deploy"
$vmBackendDockerfile = "$vmRepo/backend/Dockerfile"
$vmE2eDockerfile = "$vmRepo/deploy/e2e.Dockerfile"

function Assert-RancherDesktop {
    if (-not (Get-Command rdctl -ErrorAction SilentlyContinue)) {
        throw 'rdctl was not found on PATH. Start Rancher Desktop and add the rdctl binary to PATH first.'
    }
    # `rdctl info` succeeds only when the Rancher Desktop API is available. Its
    # output is plain text (Version, IPAddress), so treat it as a live check and
    # never parse it as JSON.
    $null = & rdctl info 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw 'Rancher Desktop appears unreachable. Confirm the app is running with Kubernetes enabled, then retry.'
    }
    Write-Host '[ok] Rancher Desktop reachable.'
}

function Invoke-RancherShell {
    param([Parameter(Mandatory = $true)][string[]]$Cmd)
    & rdctl shell @Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "rdctl shell failed: $($Cmd -join ' ')"
    }
}

function Invoke-RancherDocker {
    param([Parameter(Mandatory = $true)][string[]]$DockerArgs)
    Invoke-RancherShell (@('sh', '-c', 'DOCKER_HOST=unix:///run/docker.sock docker "$@"', 'rti-docker') + $DockerArgs)
}

function Assert-RancherContext {
    # Robust local-cluster guard: do not trust the context name (the in-VM
    # Rancher Desktop kubectl context is "default"). Verify the in-VM Kubernetes
    # API server URL is exactly the local endpoint and refuse anything else.
    $kubeUrl = (& rdctl shell kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}' 2>$null | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $kubeUrl) {
        throw 'Could not determine the in-VM Kubernetes API server URL; refusing to continue.'
    }
    $expected = 'https://127.0.0.1:6443'
    if (($kubeUrl.TrimEnd('/')) -ne $expected) {
        throw "Refusing to continue: in-VM Kubernetes endpoint is '$kubeUrl', expected $expected (local Rancher Desktop only)."
    }
    Write-Host "[ok] Local Rancher Desktop cluster verified (endpoint $expected)."
}

function Assert-LocalImagesOnly {
    # Only local images are allowed: rti/frontend:local, rti/backend:local,
    # rti/e2e:local, and the local mongo base image. This blocks any accidental
    # remote application registry refs.
    $refs = @()
    Get-ChildItem -Path $deployDir -Filter '*.yaml' -File | ForEach-Object {
        foreach ($line in (Get-Content $_.FullName)) {
            if ($line -match '^\s*image:\s*(\S+)\s*$') {
                $refs += $Matches[1]
            }
        }
    }
    foreach ($ref in $refs) {
        if ($ref -notin $allowedImages) {
            throw "Refusing to continue: manifest references image '$ref', which is not an allowed local image ($($allowedImages -join ', '))."
        }
    }
    foreach ($img in $localImages) {
        if ($refs -notcontains $img) {
            throw "Refusing to continue: required local image '$img' is missing from the deploy manifests."
        }
    }
    Write-Host "[ok] Manifests reference only allowed local images."
}

function Build-Images {
    Assert-RancherDesktop
    Write-Host "[build] Building $($localImages[0]) (context $vmFrontend) ..."
    Invoke-RancherDocker -DockerArgs @('build', '-t', 'rti/frontend:local', $vmFrontend)
    Write-Host "[build] Building $($localImages[1]) (repo root context + backend/Dockerfile) ..."
    Invoke-RancherDocker -DockerArgs @('build', '-t', 'rti/backend:local', '-f', $vmBackendDockerfile, $vmRepo)
    Write-Host "[build] Building $($localImages[2]) (e2e test image) ..."
    Invoke-RancherDocker -DockerArgs @('build', '-t', 'rti/e2e:local', '-f', $vmE2eDockerfile, $vmRepo)
    Write-Host '[build] done. Custom images are local-only; nothing is published to a remote application registry.'
}

function Assert-LocalImagesPresent {
    # Fail Deploy/Test up front if a required custom image is missing from the
    # in-VM Docker daemon. Images must be built with the Build action first.
    foreach ($img in $localImages) {
        try {
            Invoke-RancherDocker -DockerArgs @('image', 'inspect', $img) | Out-Null
        } catch {
            throw "Refusing to continue: required local image '$img' is not present in the Rancher VM Docker daemon. Run the Build action first."
        }
    }
    Write-Host '[ok] All required local images are present in the Rancher VM Docker daemon.'
}

function Deploy-Stack {
    Assert-RancherContext
    Assert-LocalImagesOnly
    Assert-LocalImagesPresent
    $coreManifests = @('00-namespace.yaml', '01-frontend.yaml', '02-backend.yaml', '03-mongo.yaml')
    foreach ($file in $coreManifests) {
        Write-Host "[deploy] Applying $file (idempotent)"
        Invoke-RancherShell @('kubectl', 'apply', '-f', "$vmDeploy/$file")
    }
    # Tags stay :local, so apply alone does not replace a pod after Build.
    # Restart only custom-image deployments to pick up the freshly built IDs.
    foreach ($dep in @('rti-frontend', 'rti-backend')) {
        Invoke-RancherShell @('kubectl', 'rollout', 'restart', "deployment/$dep", '-n', 'rti')
    }
    Write-Host '[deploy] Waiting for rollouts ...'
    foreach ($dep in @('rti-frontend', 'rti-backend', 'rti-mongo')) {
        Invoke-RancherShell @('kubectl', 'rollout', 'status', "deployment/$dep", '-n', 'rti', '--timeout=180s')
    }
    Write-Host '[deploy] done. The E2E Job (deploy/04-e2e-job.yaml) is only applied by the Test action.'
    Write-Host 'Local access:'
    Write-Host '  kubectl port-forward svc/rti-frontend -n rti 8080:80   (frontend)'
    Write-Host '  kubectl port-forward svc/rti-backend  -n rti 8081:8080 (backend API)'
}

function Show-Status {
    Assert-RancherContext
    Write-Host '=== Namespace ==='
    Invoke-RancherShell @('kubectl', 'get', 'namespace', 'rti')
    Write-Host '=== Workloads ==='
    Invoke-RancherShell @('kubectl', 'get', 'deployments,jobs,pods,svc', '-n', 'rti')
    Write-Host '=== Local RTI images ==='
    Invoke-RancherDocker -DockerArgs @('images', '--format', '{{.Repository}}:{{.Tag}}') |
        Where-Object { $_ -match '^rti/(frontend|backend|e2e):local$' }
}

function Test-Stack {
    Assert-RancherContext
    Assert-LocalImagesOnly
    Assert-LocalImagesPresent
    Write-Host '[test] Replacing any previous e2e Job ...'
    Invoke-RancherShell @('kubectl', 'delete', 'job', 'rti-e2e', '-n', 'rti', '--ignore-not-found', '--wait=true')
    Write-Host '[test] Applying the in-cluster E2E Job (deploy/04-e2e-job.yaml) ...'
    Invoke-RancherShell @('kubectl', 'apply', '-f', "$vmDeploy/04-e2e-job.yaml")
    Write-Host '[test] Waiting up to 180s for the e2e Job to complete ...'
    $deadline = (Get-Date).AddSeconds(180)
    $didComplete = $false
    $didFail = $false
    do {
        $jobJson = (& rdctl shell kubectl get job rti-e2e -n rti -o json 2>$null | Out-String)
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not read E2E Job status.'
        }
        $job = $jobJson | ConvertFrom-Json
        $succeeded = 0
        $failed = 0
        if ($job.status -and $job.status.PSObject.Properties['succeeded']) {
            $succeeded = [int]$job.status.succeeded
        }
        if ($job.status -and $job.status.PSObject.Properties['failed']) {
            $failed = [int]$job.status.failed
        }
        $didComplete = $succeeded -gt 0
        $didFail = $failed -gt 0
        if (-not $didComplete -and -not $didFail -and (Get-Date) -lt $deadline) {
            Start-Sleep -Seconds 2
        }
    } while (-not $didComplete -and -not $didFail -and (Get-Date) -lt $deadline)
    Write-Host '[test] e2e Job logs:'
    & rdctl shell kubectl logs job/rti-e2e -n rti --tail=200 --ignore-errors
    if (-not $didComplete) {
        if ($didFail) {
            throw 'E2E test FAILED. Job reported a failed pod; check assertions above.'
        }
        throw 'E2E test timed out after 180s. Check backend/mongo rollouts and assertions above.'
    }
    Write-Host '[test] E2E PASSED. The deployed backend passed the in-cluster checks.'
}

function Destroy-Stack {
    if (-not $ConfirmDestroy) {
        throw 'Destroy refused: pass -ConfirmDestroy to delete the rti namespace. This is destructive and irreversible.'
    }
    Assert-RancherContext
    Write-Host '[destroy] Deleting namespace rti ...'
    Invoke-RancherShell @('kubectl', 'delete', 'namespace', 'rti', '--timeout=120s')
    Write-Host '[destroy] done. Local images were kept; use Build to recreate them.'
}

if (-not (Test-Path $deployDir)) {
    throw "Deploy directory not found: $deployDir. Run this script from the repository checkout."
}

Assert-RancherDesktop

switch ($Action) {
    'Build'   { Build-Images }
    'Deploy'  { Deploy-Stack }
    'Test'    { Test-Stack }
    'Status'  { Show-Status }
    'Destroy' { Destroy-Stack }
}
