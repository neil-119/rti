# RTI Pending Work

This directory contains handoff briefs for the remaining RTI work. Each brief is intended to be given to one implementation agent without requiring it to rediscover product decisions or security boundaries.

## Current baseline

- `backend/` is an Axum control-plane service with memory and Mongo repositories. It already models teams, projects, seasons, episodes, scenes, takes, runners, queued jobs, control-plane messages, and WebRTC signaling metadata.
- `frontend/` is a SvelteKit application that preserves the migrated prototype design. It now has Firebase browser sign-in, a guarded `/login` route, safe internal return-path handling, and a default API token source that fetches the current Firebase ID token at request time.
- `runner/` is a Tauri v2 scaffold. It must remain a control-plane client until the peer-to-peer data-plane work is complete.
- `deploy/` and `scripts/deploy-rancher.ps1` provide a local Rancher Desktop/K3s deployment with ephemeral MongoDB and test-only bearer authentication. It is intentionally local only.

## Cross-cutting decisions

1. Firebase identifies a user. It does not determine an RTI tenant. RTI stores tenant memberships in MongoDB and authorizes the selected tenant on every tenant-scoped request.
2. Firebase ID tokens are sent only in `Authorization: Bearer <token>` headers. Do not put them in URLs, logs, local storage, or persistent desktop storage.
3. The backend control plane transports bounded metadata only. Media, previews, model artifacts, and other material payloads must not travel through the cloud control plane.
4. Runner asset transfer must use direct peer-to-peer transport, beginning with WebRTC and `stun:stun.cloudflare.com:3478`. There is no TURN service in the current scope.
5. A runner acknowledgement means that a job was received. It must never mean that media generation completed.
6. `RTI_ALLOW_TEST_AUTH=true` is permitted only by the documented local deployment/test setup. Production-like code must fail closed without Firebase configuration.
7. Preserve the visual design and assets already migrated into `frontend/`; do not replace the product UI with a generic dashboard.
8. Do not commit, push, or deploy live workloads as part of an implementation handoff. Leave changes uncommitted for review.

## Handoff protocol

Every agent should:

1. Read `C:\repos\rti\AGENTS.md` first.
2. Work only in the paths listed by its assigned brief.
3. Use checked `apply_patch` changes for non-trivial source edits.
4. Keep package-manager caches and temporary dependencies outside the repository as directed by `AGENTS.md`.
5. Add tests matching the brief and run the listed local validation commands.
6. Return a structured report with changed paths, validation output, security considerations, deferred work, and exact revision metadata. Do not promote or commit independently.

## Recommended sequence

1. `01-backend-firebase-and-memberships.md` is currently assigned to Local Engineer run `run_NWtmF8e-NVSLZJrP`. Do not start a competing implementation until that run is reviewed or cancelled.
2. `02-frontend-tenant-auth-and-api.md` depends on the backend membership contract.
3. `03-frontend-workspace-workflows.md` can begin design-preserving UI/API work once the API contract is confirmed.
4. `04-runner-desktop-auth-and-control-plane.md` depends on the Firebase and runner API contract.
5. `05-webrtc-peer-data-plane.md` depends on runner identity and control-plane signaling.
6. `06-runner-model-catalog.md` can proceed independently after the runner UI/state boundaries are understood; it must not implement downloads.
7. `07-test-e2e-and-coverage.md` and `08-local-deployment-and-integration.md` should finish after the feature tasks they exercise.

## Task briefs

- [01 Backend Firebase identity and memberships](01-backend-firebase-and-memberships.md)
- [02 Frontend tenant selection and authenticated API integration](02-frontend-tenant-auth-and-api.md)
- [03 Frontend workspace workflows, routes, and sidebars](03-frontend-workspace-workflows.md)
- [04 Tauri runner authentication and control plane](04-runner-desktop-auth-and-control-plane.md)
- [05 WebRTC peer-to-peer asset data plane](05-webrtc-peer-data-plane.md)
- [06 Runner model catalog and future download contract](06-runner-model-catalog.md)
- [07 Automated tests, E2E coverage, and quality gates](07-test-e2e-and-coverage.md)
- [08 Local Rancher deployment and integration verification](08-local-deployment-and-integration.md)
