# Real-Time Imagination (RTI)

**Generate, preview, extend, and stitch AI video, voice, and keyframes locally on your own GPU—right inside your favorite AI chat app.**

RTI connects your local GPU hardware to any Model Context Protocol (MCP) compatible AI harness (Antigravity, Claude, ChatGPT, Cursor, and more) using a lightweight Node.js/TypeScript control-plane and a Rust/Tauri local runner. Everything happens directly in chat—no standalone web studio tabs required.

---

## Quick Start (5 Steps)

1. **Create an RTI Account**  
   Sign up for an account on the RTI website.

2. **Install the Runner & `.safetensors` Models on Your Hardware**  
   Install or build the RTI Runner (`runner/`) on the machine with your GPU, and place your model weights in the runner's `models/` directory (`RTI_MODELS_DIR`).  
   > **`.safetensors` Only Policy:** RTI strictly accepts `.safetensors` weights (`.ckpt`, `.pt`, `.bin`, `.pth`, and `.pickle` files are blocked).

3. **Log In to Your Account on the Runner**  
   Authenticate your runner via browser/LAN login and start it:
   ```powershell
   # Log in once (opens/prints browser login URL)
   .\scripts\login-runner.ps1

   # Start the desktop runner (or add -Headless for CLI daemon mode)
   .\scripts\run-tauri.ps1
   ```

4. **Install the Skill & Connect Your AI Harness to the MCP Server**  
   - Install the MCP agent skill at [`skills/rti-mcp/SKILL.md`](skills/rti-mcp/SKILL.md) (and optionally [`skills/rti-director/SKILL.md`](skills/rti-director/SKILL.md) for cinematic prompt engineering).
   - Start the RTI MCP Server (`server/`) and add it to your chat/agent harness over **HTTP** (`http://localhost:8081/mcp`), **SSE** (`http://localhost:8081/mcp/sse`), or **STDIO** (`node server/dist/mcp-stdio.js`).
   - *Tip for mobile or remote chat clients:* Bind `HOST=0.0.0.0` and use your machine's LAN IP (e.g., `http://192.168.x.x:8081/mcp`).

5. **Start Prompting in Chat**  
   Ask your agent:
   - *"Check which GPU runners and models I have online."*
   - *"Generate a 5-second 16:9 video with synced dialogue of..."*
   - *"Extend that shot from its last frame, then stitch the clips together with a 0.5s crossfade."*

---

## Supported Models & Capabilities

All models run locally on your runner using verified `.safetensors` weights:

| Model ID | Capabilities |
| :--- | :--- |
| `minimax-h3-fl2va-int8.safetensors` *(default)* | Synchronized 24 fps video + 32 kHz audio, first-frame continuation, reference image + reference voice lip-sync |
| `minimax-h3-fastvideo-8step.safetensors` | Fast 8-step distilled video + audio prototyping |
| `wan-2.1-t2v-14b-fp8.safetensors` | High-resolution cinema video and complex motion |
| `ming-3.0-tts-0.5b.safetensors` | Zero-shot voice cloning, 44.1 kHz speech synthesis, native speed/pitch/volume/emotion/style prosody controls (`speech_speed`, `speed`, `speech_pitch`, `speech_volume`, `emotion`, `speech_style`), and inline paralinguistic tags (`[Breathing]`, `[Laughter]`, `[Sigh]`, etc.) |
| `sdxl-base-1.0.safetensors` | Text-to-image and keyframe generation |

---

## Running the MCP Server & Control-Plane (`server/`)

The MCP server manages authentication, runner registration, SQLite persistence (`rti.sqlite`), HTTP/SSE/STDIO MCP endpoints, FFmpeg stitching, and byte-range asset streaming.

### Option A: Local Docker Compose

```powershell
# Build image and start container (maps ports 8081 and 3000 -> 8080)
.\scripts\deploy-docker.ps1 Build
.\scripts\deploy-docker.ps1 Deploy

# Inspect status/logs or tear down
.\scripts\deploy-docker.ps1 Status
.\scripts\deploy-docker.ps1 Logs
.\scripts\deploy-docker.ps1 Destroy -ConfirmDestroy
```

### Option B: Run Directly with Node.js

```powershell
pnpm --dir server install
pnpm --dir server build

# Start HTTP + SSE MCP server (set HOST=0.0.0.0 for LAN/mobile access)
$env:PORT = "8081"
$env:HOST = "0.0.0.0"
$env:RTI_SQLITE_PATH = "$HOME\.rti\rti.sqlite"
$env:RTI_ALLOW_TEST_AUTH = "true" # Local dev only! Never enable in production.
pnpm --dir server start
```

### Connecting via STDIO (Local Harnesses)

For desktop harnesses that spawn MCP servers over STDIO, configure:

```json
{
  "mcpServers": {
    "rti": {
      "command": "node",
      "args": ["C:/repos/rti/server/dist/mcp-stdio.js"],
      "env": {
        "RTI_SERVER_URL": "http://localhost:8081",
        "RTI_SQLITE_PATH": "C:/Users/<you>/.rti/rti.sqlite"
      }
    }
  }
}
```

Or via HTTP/SSE:
- **HTTP JSON-RPC**: `http://localhost:8081/mcp`
- **SSE**: `http://localhost:8081/mcp/sse` (messages: `POST /mcp/messages`)
- **Headers**: `Authorization: Bearer <token>` and optional `x-rti-tenant-id: <tenant_id>`

---

## MCP Tools & Resources Exposed

- **Resources**: `rti://runners`, `rti://takes`, `rti://takes/<take_id>`, `rti://catalog`
- **Tools**:
  - `rti_list_runners` — Inspect online runners, GPU/VRAM specs, and installed `.safetensors` models
  - `rti_get_model_catalog` — List supported `.safetensors` models and capabilities
  - `rti_generate_take` — Enqueue video, audio, voice, or image generation (supports `aspect_ratio`, `camera_movement`, `duration_sec`, `first_frame_path`, `reference_image_paths`, `reference_audio_path`)
  - `rti_get_job_status` — Track live pipeline stage, progress, and output asset ID
  - `rti_list_takes` & `rti_get_asset` — Browse takes and retrieve range-streamable MP4/WAV/PNG URLs
  - `rti_stitch_takes` — Stitch and trim multiple takes (`cut` or `crossfade`) with FFmpeg
  - `rti_cancel_job` — Cancel a queued or active job
  - `rti_render_widget` — Return self-contained HTML5 inline chat widgets (`take-config`, `take-player`, `sequence-stitcher`)

---

## Runner CLI Reference (`runner/`)

The Rust/Tauri runner executes local inference and streams results to your control-plane:

```powershell
# Desktop GUI
.\scripts\run-tauri.ps1

# Headless CLI worker (no GUI window)
.\scripts\run-tauri.ps1 -Headless

# Automatically unload models from VRAM after generation
.\scripts\run-tauri.ps1 -AutoUnloadModels

# Direct binary subcommands
rti-runner login     # Browser/PKCE login
rti-runner logout    # Clear saved credentials
rti-runner cli       # Headless worker mode
```

---

## Model Weight File Format Policy

**ONLY `.safetensors` files are permitted** for all models, checkpoints, VAEs, and embeddings across RTI. Unsafe or executable serialization formats (`.ckpt`, `.pt`, `.bin`, `.pth`, `.pickle`) are strictly prohibited and rejected at both the MCP control-plane and runner levels.

---

## Repository Structure & Tests

- [`server/`](server/) — Node.js/TypeScript Control-Plane, SQLite store, FFmpeg stitcher, inline HTML widget renderer, and MCP HTTP/SSE/STDIO server
- [`runner/`](runner/) — Rust/Tauri local GPU inference runner (`MiniMax H3`, `FastH3`, `Wan 2.1`, `Ming 3.0 TTS`, `SDXL`)
- [`skills/`](skills/) — Portable AI agent skills: [`rti-mcp`](skills/rti-mcp/SKILL.md) and [`rti-director`](skills/rti-director/SKILL.md)
- [`scripts/`](scripts/) — PowerShell helpers for runner execution, login, and Docker Compose deployment
- [`models/`](models/) — Local `.safetensors` weights directory
- [`archive/`](archive/) — Archived legacy backend/frontend components

Run the server build and test suite:

```powershell
pnpm --dir server build
pnpm --dir server test
```
