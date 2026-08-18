# Local Rancher Deployment and Integration Verification

## Objective

Keep RTI's Rancher Desktop/K3s deployment reproducible and safe while adding the configuration and test seams needed by completed features. Verify the complete local stack only after feature changes have been reviewed and a human explicitly approves live local validation.

## Scope

Work in `C:\repos\rti\deploy\`, `C:\repos\rti\scripts\`, Dockerfiles, and related local deployment documentation. Coordinate with backend/frontend/runner owners for configuration names and ports. Do not deploy to AKS, publish images to an external registry, add ingress exposure, or change unrelated Kubernetes clusters.

## Current local deployment contract

- Use `scripts/deploy-rancher.ps1` actions: `Build`, `Deploy`, `Test`, `Status`, `Destroy`.
- The script must verify Rancher Desktop's K3s API endpoint is exactly `https://127.0.0.1:6443` from inside the VM.
- Images are local only: `rti/frontend:local`, `rti/backend:local`, `rti/e2e:local`; use `imagePullPolicy: Never`.
- Namespace is `rti`.
- MongoDB is ephemeral and has no persistent volume.
- Test bearer authentication is permitted only by local deployment manifest, never production/shared manifests.
- No ingress is exposed. Local access is by port-forward.

## Required implementation

### Configuration alignment

1. Audit backend/frontend/runner environment variables against Dockerfiles and manifests after Firebase/membership work lands.
2. Ensure production-like local modes use placeholders/fail-closed behavior when real Firebase configuration is absent. Keep explicit local E2E test-auth mode isolated.
3. Add only the environment variables required by reviewed feature contracts. Do not inject Firebase credentials or service-account secrets into committed manifests.
4. CORS configuration must remain an explicit local allowlist. No wildcard origin/header changes.
5. Add readiness/liveness probes that reflect each service's actual safe startup state without making a service available before critical configuration is valid.

### Image and script ergonomics

1. Keep `Build`, `Deploy`, `Test`, and `Status` idempotent with clear failure messages.
2. Make image rebuild behavior deterministic when frontend/backend source or lockfiles change.
3. Preserve safeguards preventing Docker Desktop, AKS, remote registries, arbitrary image references, insecure TLS, and broad cluster operations.
4. Ensure cleanup remains explicit: only `Destroy -ConfirmDestroy` may remove the `rti` namespace.
5. Update README and `AGENTS.md` only if runtime behavior or exact commands change.

### E2E job integration

1. Make the local E2E job wait for backend/frontend readiness rather than using unbounded sleeps.
2. Pass only local test auth and non-sensitive test data to the job.
3. Extend its assertions as reviewed backend contracts become available, especially tenant membership authorization and selected-tenant behavior.
4. Keep content generation, model downloads, and material asset transfer out of the local E2E job until their dedicated tasks define safe test fixtures.

## Validation sequence

Before live local validation, run Dockerfile/config static checks and repository-local tests.

After a human reviews and explicitly approves local integration testing, run:

```powershell
cd C:\repos\rti
.\scripts\deploy-rancher.ps1 Build
.\scripts\deploy-rancher.ps1 Deploy
.\scripts\deploy-rancher.ps1 Test
.\scripts\deploy-rancher.ps1 Status
```

Confirm:

1. The guard identifies Rancher Desktop/K3s, not AKS or another context.
2. All images are local and no remote application image is pushed.
3. Namespace stays `rti`.
4. Frontend and backend become ready.
5. The E2E job completes and asserts intended control-plane behavior.
6. No ingress or LAN exposure is created.

## Deliverables

- Updated manifests/scripts only where feature configuration requires it.
- Clear local-only operational documentation.
- A validation report listing exact commands, cluster guard evidence, pod/job status, and E2E results.
- No live deployment unless separately approved after review.
