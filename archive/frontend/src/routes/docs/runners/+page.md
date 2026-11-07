# Runners

The RTI Runner is currently a Tauri/Rust control-plane scaffold. It can poll for bounded job and message metadata, store an inbox batch durably, and acknowledge receipt. It does not yet run inference, download models, mint Firebase tokens, or upload artifacts.

## Current setup

The runner requires the backend URL, tenant ID, runner ID, and public Firebase project settings described in `runner/.env.example`. Public Firebase settings are not credentials: until interactive desktop login is implemented, the runner deliberately fails closed and sends no authenticated request.

## Control-plane contract

Authenticated runner requests use these tenant-scoped endpoints:

- `GET /runners/{id}/inbox`
- `POST /runners/{id}/ack`
- `POST /runners/{id}/messages`

Every request carries a fresh Firebase bearer token and `X-RTI-Tenant-Id`. An acknowledgement means the validated inbox metadata was durably received; it does not mean generation completed.

Media and model bytes are outside the HTTP control plane. The data-plane boundary is WebRTC-only and currently uses Cloudflare STUN without TURN or cloud-storage fallback.
