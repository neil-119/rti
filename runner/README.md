# RTI Runner

Native Rust GPU runner, local stdio MCP server, and desktop app for RTI.

## Modes

- **Headless GPU daemon (`rti-runner --headless`)**: Runs local inference workloads (`.safetensors` only), stores job/take state locally (`<enclave_dir>/runner_state.json`), and serves the direct LAN/VPN HTTP API on port `8787`.
- **Local stdio MCP server (`rti-runner mcp`)**: Connects desktop/IDE MCP clients directly to your GPU runners over LAN/VPN HTTP (`:8787`) — zero Node.js, zero `mcp-remote`, zero cloud relay.
- **Desktop app (`rti-runner login`)**: Interactive Firebase sign-in and GUI management for desktop builds (`--features desktop`).

## Direct LAN/VPN HTTP API (`:8787`)

Binds `RTI_RUNNER_BIND_ADDR` (default `0.0.0.0:8787`, or `RTI_RUNNER_PORT`) and advertises `RTI_RUNNER_ADVERTISE_URL` (auto-detected LAN IPv4 if unset; set explicitly when running behind Docker bridge networking):

- `GET /healthz` — Runner health, `runner_id`, `name`, and `mode: "lan-direct"`.
- `POST /rpc` — Authenticated JSON RPC dispatch (job submission, status, inspection, stitching, takes, profiles).
- `GET /assets` — List enclave assets.
- `GET /assets/<name>` — Download/stream rendered media assets directly.
- `PUT /assets/<name>?normalize_audio_32k=true` — Atomic upload up to 2 GiB (with optional `32 kHz` stereo `<= 15s` PCM WAV normalization for voice refs).

## Security & Authentication

- **Zero-trust verification (independent of Cloudflare)**:
  1. If `RTI_LAN_SECRET` is set, validates `Authorization: Bearer <secret>` using constant-time SHA-256 comparison.
  2. Otherwise validates the Firebase ID token directly against Google Identity Toolkit (`identitytoolkit.googleapis.com/v1/accounts:lookup`) and enforces `localId == owner_uid` (5-minute SHA-256 digest cache).
- **Optional auth directory (`https://mcp.rti.ai`)**: Used strictly for Firebase login, Terms acceptance, and runner directory REST (`capabilities.lan_url`) — **zero WebSockets, zero Durable Objects, zero cloud relay, and zero prompts/jobs/takes/media touching Cloudflare**.
- **Offline / zero-cloud mode**: Set `RTI_RUNNER_URLS=http://<ip>:8787` (comma-separated) and `RTI_LAN_SECRET` to bypass `mcp.rti.ai` completely.
- **Model weight format policy**: Strictly **`.safetensors` only** — `.ckpt`, `.pt`, `.bin`, `.pth`, `.pickle`, `.pkl`, and `.joblib` are rejected.
