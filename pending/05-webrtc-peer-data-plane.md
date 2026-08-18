# WebRTC Peer-to-Peer Asset Data Plane

## Objective

Implement the protocol and guarded runtime foundation for direct peer-to-peer transfer of asset previews and other material payloads between RTI clients/runners. The backend remains a metadata-only signaling control plane; it must never proxy or persist the transferred data.

## Dependencies

- Runner authentication, selected tenant, and control-plane client from `04-runner-desktop-auth-and-control-plane.md`.
- Backend Firebase/membership authorization from `01-backend-firebase-and-memberships.md`.
- Existing backend signaling metadata routes in `backend/src/api/signal.rs` and `backend/src/signal.rs`.

## Scope

This is a cross-component task. Expected touch points are limited to:

- `backend/` signaling schema/routes/repositories and tests.
- `runner/` peer connection implementation and tests.
- `frontend/` only if a web peer/preview receiver UI is explicitly required.

Do not modify the broader hierarchy or create unrelated UI redesigns.

## Required architecture

### Signaling control plane

1. Use the existing authenticated, tenant-scoped signaling endpoint only for SDP offers/answers, ICE candidates, transfer metadata, and explicit transfer state transitions.
2. Add a room/transfer identifier that is unguessable, scoped to a tenant, bound to authorized peer identities/runner IDs, short-lived, and single-purpose.
3. Reject signaling messages that contain raw media, base64/blob payloads, model artifacts, arbitrary binary-looking fields, or metadata above the existing bounded size limit.
4. Store/relay no asset bytes in MongoDB or backend process memory beyond normal HTTP request handling.
5. Add expiry and cleanup behavior for stale signaling rooms/messages.
6. Ensure a participant may only read/write signaling messages for its tenant and authorized room/runner relationship.

### WebRTC transport

1. Use `stun:stun.cloudflare.com:3478` as the only ICE server in current scope.
2. Do not add TURN, third-party relay, or cloud-storage fallback without separate approval.
3. Use WebRTC data channels or a similarly direct peer-to-peer data transport that preserves the no-cloud-payload rule. If selecting a non-WebRTC fallback, stop and request approval with cost/security tradeoffs.
4. Design a framed protocol with transfer metadata before bytes: transfer ID, content type, declared byte length, SHA-256 integrity value, chunk size, and explicit sender/receiver completion states.
5. Enforce maximum transfer size, chunk count, in-flight byte limit, timeout, cancellation, and backpressure before accepting data.
6. Verify declared size and digest before marking a transfer successful. Write completed data only into a controlled application cache location, never an arbitrary server-provided path.
7. Do not execute, load, deserialize, or automatically import received payloads. Preview rendering and future model ingestion need separate explicit approvals.
8. Close channels and discard partial data on authorization change, sign-out, tenant switch, verification failure, or timeout.

### UI and user experience

1. Show clear signaling/connection/transfer status without exposing SDP, ICE candidates, IP addresses, tokens, or private paths.
2. Require a deliberate user or reviewed job action before sending a preview/asset.
3. Provide cancellation and error states.
4. Do not claim that a peer-to-peer transfer succeeded until receiver digest verification completes.

## Security invariants

- No material asset/model payload reaches the backend HTTP API, database, logs, or queue.
- WebRTC signaling is authenticated and tenant/peer scoped.
- Untrusted transfer metadata cannot choose local paths, commands, MIME handlers, or model loaders.
- Failed direct connectivity is reported as unavailable; it is not silently routed through cloud infrastructure.
- The absence of TURN may make some NAT pairs unavailable. That limitation is expected for this phase and must be visible to users.

## Tests

Build layered tests:

1. Backend unit/API tests for room authorization, expiry, tenant isolation, and metadata rejection.
2. Protocol tests for frame sequencing, size cap, digest mismatch, duplicates, cancellation, timeout, and replay protection.
3. Two-peer local integration test where supported by the runtime; verify receiver byte digest and verify backend never receives chunk payloads.
4. Negative test that a media-like/base64 payload is rejected by signaling/control plane.
5. Negative test that failed peer connection does not fall back to cloud upload.

Do not require real internet peers or TURN in deterministic CI tests. Use local peer connections or test doubles for ICE behavior where needed.

## Deliverables

- Short protocol specification with message schemas, state machine, limits, expiry, and error semantics.
- Backend signaling authorization/expiry implementation.
- Runner direct-transfer implementation with bounded local cache behavior.
- Tests proving backend metadata-only behavior and verified direct transfer.
- Explicit documentation of no-TURN connectivity limitations.
