# RTI Runner

Tauri v2 desktop runner scaffold. It contains a cancellable RTI control-plane
poll loop that records received jobs durably before acknowledgement, plus a
bounded metadata-posting client. The desktop app does not start either path
until interactive Firebase login is implemented. It does not generate media,
download models, mint Firebase tokens, or transfer assets yet.

## Security boundary

- Firebase configuration is placeholder-only. The token provider fails closed
  until a real interactive Firebase login is implemented; no service-account or
  private-key file is accepted.
- Runner data-plane payloads must use `webrtc://` and the exact Cloudflare STUN
  endpoint `stun:stun.cloudflare.com:3478`. The HTTP control plane carries only
  64 KiB-bounded metadata and rejects media/model/binary-looking keys.
- The HTTP contract is `GET /runners/{id}/inbox`, `POST /runners/{id}/ack`, and
  `POST /runners/{id}/messages`. An ack means **received**, never completed.
- Model download controls are deliberately absent. Hugging Face model download
  support will be added only after its policy, storage, and integrity design is
  approved.

Copy `.env.example` to an environment file and supply real Firebase values when
available. Until then the application shows configuration/authentication state
but sends no network request.
