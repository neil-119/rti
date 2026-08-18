# Tauri Runner Authentication and Control Plane

## Objective

Evolve the Tauri v2 runner from a scaffold into a secure authenticated control-plane client. It must log in with the same Firebase identity mechanism as the web frontend, register with RTI, poll for bounded metadata, acknowledge received jobs, and asynchronously post its own metadata messages.

It must not generate media, download models, or transport assets through the HTTP control plane.

## Scope

Work only in `C:\repos\rti\runner\`, plus narrowly scoped backend contract changes only if they are necessary and coordinated with the backend owner.

Existing runner files:

- `src-tauri/src/auth.rs` — placeholder authentication boundary.
- `src-tauri/src/control.rs` — control loop.
- `src-tauri/src/gateway.rs` and `src-tauri/src/transport.rs` — API access boundaries.
- `src-tauri/src/model.rs` — runner domain state.
- `src-tauri/src/config.rs` — configuration.
- `src-tauri/src/lib.rs` and `src-tauri/src/main.rs` — Tauri application entry points.
- `ui/` — desktop runner UI.
- `src-tauri/tests/control_flow.rs` — existing test surface.

## Dependencies

- Backend Firebase and membership contract from `01-backend-firebase-and-memberships.md`.
- Selected-tenant/session behavior from `02-frontend-tenant-auth-and-api.md` should be treated as a product reference, not reused as browser code.
- WebRTC data transfer is explicitly out of this task; coordinate with `05-webrtc-peer-data-plane.md` for signaling contract needs.

## Required implementation

### Firebase desktop login

1. Use a Firebase-supported desktop-compatible flow appropriate for Tauri. Prefer a system-browser OAuth flow with a loopback or custom-scheme callback and PKCE where Firebase supports it.
2. Reuse Firebase's identity model. Do not accept Firebase web API keys as credentials, do not use a service account, and do not implement custom OAuth or token-signing logic.
3. Store only the minimum durable credential material required by the chosen Firebase-supported flow, using Tauri/OS secure storage. Never store access/ID tokens in plaintext files, logs, localStorage, or app configuration.
4. Refresh or reacquire a Firebase ID token before control-plane requests. Do not infer user identity from unverified token contents.
5. Fail closed when Firebase configuration is absent or interactive login is incomplete.
6. Add an explicit sign-out action that clears secure credentials and runner session state.

### Tenant and runner identity

1. Retrieve the RTI session/membership list after Firebase login.
2. Require an authorized tenant selection before runner registration or poll operations.
3. Register a runner with minimal explicit metadata: display name, supported control-plane capabilities, application version, and platform. Do not collect or send filesystem paths, arbitrary environment variables, private network topology, or model files.
4. Persist a server-assigned runner ID only in secure or app-scoped storage appropriate to the tenant/user context. Validate it against current authenticated tenant/session before reuse.

### Poll, receipt, and outbound messages

1. Implement a cancellable poll loop using existing runner endpoints:
   - `GET /runners/{id}/inbox`
   - `POST /runners/{id}/ack`
   - `POST /runners/{id}/messages`
2. Send the current Firebase ID token and selected tenant header on every tenant-scoped request.
3. Exponentially back off temporary failures with jitter and a bounded ceiling. Do not spin or hammer the API on auth errors; transition to reauthentication/disabled state instead.
4. Acknowledge only after the runner durably records that it received the job metadata. An acknowledgement must not start generation and must not mark a take complete.
5. Give every runner-originated message a stable client message ID so backend idempotency protects retries.
6. Enforce the backend metadata-only boundary locally too: reject or refuse to enqueue media/model/binary-looking payloads and payloads over the documented size cap.
7. Surface clear UI states: signed out, authenticating, tenant selection required, registering, online/polling, transient backoff, unauthorized, and stopped.

## Security constraints

- No embedded service-account credentials or private keys.
- No fallback shared API key or test bearer token in desktop production builds.
- No disabling TLS verification.
- No raw token logging, analytics, crash reports, or debug UI display.
- No background operation after sign-out.
- No generation action, arbitrary command execution, model download, or filesystem write based on a received control-plane message.

## Tests and validation

Use trait-based/test-double transport and token providers. Tests must not call Firebase or require real accounts.

Cover:

1. Login/configuration absence fails closed.
2. Selected tenant is required before registration/polling.
3. Each request uses current token and selected tenant header.
4. Poll retries are bounded and back off.
5. A job is durably recorded before it is acknowledged.
6. Duplicate messages/jobs do not duplicate local work.
7. Sign-out stops polling and clears sensitive session state.
8. Control-plane payload guard rejects data-plane-like content.

Run the relevant Rust and Tauri checks documented by the runner project. Do not install Rust or Tauri via curl; use the configured worker image/toolchain.

## Deliverables

- A reviewed Firebase desktop-login design note describing callback, secure storage, refresh, and sign-out behavior.
- Secure runner control loop and UI state.
- Hermetic tests for authentication/control behavior.
- Explicit list of capabilities still deferred to the WebRTC and model-catalog tasks.
