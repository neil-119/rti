# Automated Tests, E2E Coverage, and Quality Gates

## Objective

Codify reliable unit, integration, browser/UI, desktop-runner, and local-cluster E2E coverage for RTI. The goal is to make security and delivery invariants observable before any reviewed local deployment.

## Scope

This task may touch tests and test configuration in `backend/`, `frontend/`, `runner/`, `deploy/`, and `scripts/`. It should not change product behavior except where a small test seam is required. Coordinate with feature owners rather than editing their active production files in parallel.

## Coverage model

### Backend unit/API tests

Cover:

1. Firebase production configuration fails closed when absent or verifier initialization fails.
2. Test-only authentication requires the explicit flag.
3. Tenant bootstrap/session/membership selection and cross-tenant rejection.
4. Parent hierarchy validation: team → project → season → episode → scene → take.
5. Take queueing is idempotent where an idempotency key is supplied.
6. Runner registration, polling, acknowledgement, receipt behavior, outbound metadata messages, and retry semantics.
7. Acknowledgement means received and does not complete generation.
8. Metadata limits reject media/model/binary-like payloads.
9. Signaling room authorization and expiry once the WebRTC task lands.

### Mongo integration tests

Run against isolated disposable MongoDB. Cover indexes, membership uniqueness, tenant-scoped reads/writes, hierarchy integrity, runner messaging, and cleanup. Do not point tests at a user Mongo instance.

### Frontend tests

Introduce the smallest maintainable Svelte/SvelteKit test stack if one is not present. Cover:

1. Firebase auth state boundaries with mocked Firebase APIs.
2. No raw token persistence.
3. Safe return path rejects external/scheme-relative targets.
4. Tenant bootstrap, selected tenant, API headers, denied session, sign-out cleanup.
5. Main navigation and project/take workflow state transitions.
6. Disabled/placeholder runner download and future model download controls are not misleading.

### Runner tests

Use test-double transport/token providers. Cover:

1. Failed/absent auth configuration.
2. Tenant selection requirement.
3. Registration and polling lifecycle.
4. Current-token/header behavior.
5. Backoff, cancellation, sign-out stop behavior.
6. Durable receive-before-ack semantics.
7. Metadata-only outbound guard.
8. WebRTC protocol framing and digest behavior after the data-plane task lands.

### Local Rancher E2E

Extend `deploy/04-e2e-job.yaml` or split jobs intentionally. Current coverage includes frontend availability, backend health, hierarchy creation, runner registration, take queueing, inbox receipt, repeated acknowledgement, queued/received invariant, and cross-tenant runner rejection.

Add coverage for:

1. Tenant bootstrap and session authorization once real membership API exists.
2. Required tenant selection header in production-like test configuration.
3. No cross-tenant CRUD access across hierarchy and runners.
4. Frontend static application delivery for login and protected route shell.
5. Optional two-peer data-plane test only after WebRTC implementation, ensuring no payload reaches the backend.

## Quality gates

Create documented commands that can be run locally without live credentials:

```powershell
# Backend
cd C:\repos\rti\backend
cargo fmt --check
cargo test
cargo clippy -- -D warnings

# Frontend
cd C:\repos\rti\frontend
$env:NODE_OPTIONS='--use-system-ca'
pnpm install --frozen-lockfile
pnpm check
pnpm build

# Local deployment after reviewed approval only
cd C:\repos\rti
.\scripts\deploy-rancher.ps1 Build
.\scripts\deploy-rancher.ps1 Deploy
.\scripts\deploy-rancher.ps1 Test
```

Do not run the deployment commands automatically as part of implementation. `AGENTS.md` requires human review and explicit approval first.

## Reporting requirements

1. Report exact suites and test counts.
2. Separate unit, Mongo integration, frontend, runner, and cluster E2E results.
3. State what remains intentionally untestable without real credentials, devices, or approved data-plane setup.
4. Avoid coverage-percentage theater. Identify the concrete security and workflow invariants exercised.

## Deliverables

- Hermetic test fixtures and documented commands.
- Updated E2E job/script coverage with clear assumptions.
- A concise coverage matrix mapping requirements to tests.
- No live cluster changes or production deployments without explicit approval.
