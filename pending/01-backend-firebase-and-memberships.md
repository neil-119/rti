# Backend Firebase Identity and Tenant Memberships

## Status

An implementation is currently in progress in Local Engineer run `run_NWtmF8e-NVSLZJrP` (`agt_kPhZmR-ilIxzNPBD`). Review that run before assigning another agent to the same code. This document is the authoritative handoff brief if the run is cancelled, incomplete, or needs follow-up.

## Objective

Replace the backend's production Firebase placeholder with maintained Firebase ID-token verification and add database-backed RTI tenant membership authorization.

The result must make Firebase responsible for identity only. RTI's MongoDB remains the authority for tenants, memberships, roles, and which tenant a user may select.

## Scope

Work only in `C:\repos\rti\backend\` and, if necessary, the backend-specific section of `C:\repos\rti\README.md`. Do not edit frontend, runner, Kubernetes manifests, deployment scripts, Docker files, or unrelated root files.

Primary existing files:

- `src/auth.rs` — current verifier abstraction and fail-closed placeholder.
- `src/config.rs` — environment-derived configuration.
- `src/api/mod.rs` — request authentication and CORS setup.
- `src/models.rs` — domain model types.
- `src/repo/mod.rs`, `src/repo/memory.rs`, `src/repo/mongo.rs` — repository contract and implementations.
- `src/api/crud.rs`, `src/api/runner.rs`, `src/api/signal.rs` — tenant-scoped routes.
- `tests/security.rs`, `tests/e2e_mongo.rs` — existing safety and integration coverage.

## Required implementation

### Firebase verification

1. Add the maintained crates.io dependency `firebase-auth = "0.5.1"`.
2. Use its public Axum-compatible `FirebaseAuth`/`FirebaseUser` facilities. The crate must own Google public-key retrieval, cache refresh, RS256 signature validation, `kid`, issuer, audience, and expiration checks.
3. Do not implement or embed JWT parsing, `jsonwebtoken`, JWK/JWKS fetching, key caching, `reqwest` auth calls, RSA verification, certificate parsing, Firebase REST login, custom cryptography, service-account credentials, or test JWT signing.
4. Read only `RTI_FIREBASE_PROJECT_ID` for production Firebase verification. Remove the obsolete custom JWKS URI configuration and documentation. The application must fail closed if the project ID is absent or verifier initialization fails.
5. Preserve `RTI_ALLOW_TEST_AUTH=true` exclusively for existing local tests and the local Rancher manifest. In that mode, keep the existing test bearer format so existing local integration tests can remain hermetic. It must not become a production fallback.
6. Return generic 401 responses to malformed or unverifiable Firebase tokens. Do not expose token details, key IDs, verifier network errors, or claims in client-facing messages or logs.

### Tenants and memberships

1. Add a `Tenant` model and a membership model. At minimum, a membership contains a tenant ID, Firebase UID, and role. Roles should initially be a closed enum such as `owner` and `member`.
2. Add repository methods for creating tenants, creating/listing memberships, listing a user's memberships, and checking whether a UID belongs to a tenant.
3. Implement these methods in both memory and Mongo repositories. All Mongo queries must include the relevant tenant or UID predicate rather than filtering after unconstrained reads.
4. Create a unique MongoDB index for `(tenant_id, firebase_uid)` memberships. Add useful indexes for membership lookup by UID and selected tenant.
5. Do not accept a client-provided role on tenant creation. The authenticated creator becomes the owner server-side.
6. Do not rely on Firebase custom claims for tenant authorization. Claims may be used by Firebase for identity but are not RTI membership truth.

### API contract

1. Add `POST /auth/tenants` for an authenticated Firebase user. The request body contains a bounded tenant name only. The server generates the tenant ID and creates the caller's owner membership.
2. Add `GET /auth/session`. Return the Firebase identity needed by the UI and the caller's RTI tenant memberships. Do not return tokens or raw verifier details.
3. For every existing tenant-scoped non-auth route, production requests must include `X-RTI-Tenant-Id` and pass a membership check for the authenticated Firebase UID.
4. Do not infer a tenant from Firebase token claims, URL data, or an unverified header. `X-RTI-Tenant-Id` is a selection request only; server membership lookup authorizes it.
5. Continue to populate the existing `TokenClaims`-like request context only after identity and membership verification succeed.
6. Missing selected tenant should be denied in production-like mode. A UID without membership to the requested tenant must be denied. Do not accidentally turn these into cross-tenant 404 leaks.
7. Update the explicit CORS configuration to allow `X-RTI-Tenant-Id` only when configured origins exist. Do not add wildcard origins or wildcard headers.

## Security invariants

- Production traffic is denied if Firebase project configuration is absent.
- A user cannot access tenant B merely by sending tenant B in `X-RTI-Tenant-Id`.
- A user cannot create an owner membership for another user through public API input.
- Authentication and tenant membership checks apply equally to hierarchy CRUD, takes, runner routes, and signaling routes.
- Test authentication cannot be enabled accidentally through normal production defaults.
- No signed test token, private key, Firebase secret, or service-account file is committed.

## Tests

Use a fixed/injected identity `AuthVerifier` test double. Do not make tests depend on Firebase network access and do not generate JWTs.

Add or update tests for:

1. Tenant bootstrap creates a tenant and an owner membership for the authenticated UID.
2. Session endpoint returns only the caller's memberships.
3. User A cannot request tenant B by changing `X-RTI-Tenant-Id`.
4. Missing selected-tenant header is rejected in production-like auth mode.
5. Missing Firebase project configuration fails closed.
6. Existing test-only bearer auth remains available only when explicitly enabled.
7. Existing hierarchy, runner, receipt, and take acknowledgement semantics continue to pass.
8. Mongo repository tests cover membership uniqueness and tenant-scoped lookup behavior without leaking cross-tenant data.

Run:

```powershell
cd C:\repos\rti\backend
cargo fmt --check
cargo test
cargo clippy -- -D warnings
```

## Deliverables

- Reviewed source and test changes only in backend scope.
- Updated `backend/.env.example` and backend README documentation if the contract changes.
- A concise API contract note describing `Authorization`, `X-RTI-Tenant-Id`, `GET /auth/session`, and `POST /auth/tenants`.
- Structured final report listing the exact `firebase-auth` version, Firebase behavior delegated to the crate, changed paths, validation, and deferred concerns.
