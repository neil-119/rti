# RTI Studio

Secure, multi-tenant generative media workspace and peer-to-peer compute runner for video, audio, and image generation.

---

## Overview

RTI Studio is a distributed platform for organizing, generating, and streaming generative media. It consists of:
1. **Cloud Backend**: High-performance Axum Rust API server providing multi-tenant isolation, job scheduling, anti-thrashing queue dispatch, and metadata-only WebRTC WebSocket signaling.
2. **Web Frontend**: Modern SvelteKit 5 / Svelte runes web application with project workspaces (Seasons → Episodes → Scenes → Takes), runner queue management, and real-time WebRTC media playback.
3. **Desktop & CLI Runner**: High-throughput compute worker powered by Rust, Tauri, and Candle that runs models locally on hardware (such as NVIDIA GeForce RTX GPUs) and streams outputs peer-to-peer directly to browsers via WebRTC data channels.

---

## Key Features

- **Project Workspace**: Hierarchical storytelling structure (*Seasons → Episodes → Scenes → Takes*) with synchronized audio/video prompts, duration controls, transitions, and camera directions.
- **Strict SafeTensors Policy**: Exclusively loads and processes `.safetensors` files. Legacy or insecure formats (`.pt`, `.ckpt`, `.bin`, `.pth`, `.pickle`) are strictly prohibited and rejected by security filters.
- **Pure Rust Candle Inference**: In-process execution of advanced video generation models (MiniMax H3, Wan 2.1, LTX-Video) using memory-mapped `.safetensors` with zero external Python dependencies.
- **WebRTC Direct Data Plane**: Rendered media streams directly from the runner to the client browser over peer-to-peer WebRTC data channels using Cloudflare public STUN. Asset bytes never transit or store on cloud servers.
- **Intelligent Queue Scheduling**: Anti-thrashing tiered job scheduler with warm-model prioritization, starvation recovery, and manual priority overrides.
- **Automatic Model Unloading**: Optional memory management toggle to immediately evict models and release GPU VRAM/RAM when idle.
- **Dual Runner Modes**: Full desktop GUI application or headless background daemon with CLI login support over LAN/mobile devices.

---

## Multi-Modality Scene Takes: Video Generation & Speech Synthesis (Ming 3.0)

RTI Studio supports unified multi-modal scene take composition directly inside the Take generation workspace:

### 1. Modality Selection
- **Default State**: Neither modality is enabled initially. Creators explicitly toggle **🎬 Video Scene** and/or **🎙️ Speech & Dialogue (Ming 3.0)**.
- **Dual Take (Video + Speech)**: Generates video via the chosen visual pipeline (Wan 2.1, MiniMax FastVideo, LTX-Video) and synthesizes 44.1 kHz speech dialogue via `inclusionAI/Ming-3.0-tts-0.5B`, automatically muxing or mixing the audio onto the video container.
- **Video Only**: Standard video generation with optional ambient soundtrack.
- **Speech Only**: Pure audio take producing a studio-quality 44.1 kHz 16-bit PCM WAV asset.

### 2. Speech & Paralinguistic Controls
The speech prompt supports inline paralinguistic emotion and non-verbal expression tags parsed at exact character offsets:
- Supported tags: `[laugh]`, `[laughter]`, `[sigh]`, `[breath]`, `[whisper]`, `[gasp]`, `[snicker]`, `[hesitation]`, `[throat-clearing]`, `[applause]`, `[cheering]`, `[pause]`, `[emphasis]`, `[singing]`.
- Example: `"Hello world! [laugh] The weather is mighty cloudy today, but at least there's no rain!"`

### 3. Voice Modes & Zero-Shot Voice Cloning
- **Preset Voices**: Built-in character voices (`US_Stella`, `US_Eric`, `studio_narrator`, `cheerful_host`, `cinematic_deep`).
- **Voice Design**: Natural-language speaker description (e.g. *"Warm baritone narrator with steady cinematic cadence"*).
- **Voice Cloning**: Zero-shot speaker cloning from a reference audio file (`.wav`, `.mp3`, `.flac`) uploaded locally or selected from project assets, powered by the pure-Rust CAM++ speaker extractor (`campplus.safetensors`).
  > [!IMPORTANT]
  > **Responsible Voice Cloning Notice**: Voice cloning must be used ethically and strictly with the explicit consent of the original speaker or rights holder. Unauthorized impersonation without permission is prohibited.

### 4. Audio Mixing & Ambient Muting
- When both Video and Speech are enabled, creators can toggle **`🎵 Ambient On`** or **`🔇 Ambient Muted`** in the Video section.
- **Ambient On**: Background environmental sounds from video models (e.g. BigVGAN v2 in MiniMax FastVideo) are mixed under spoken dialogue with automatic volume ducking (`amix` filter).
- **Ambient Muted**: Ambient track is suppressed; Ming 3.0 speech dialogue is applied as the sole exclusive audio track.

### 5. Native Audio-Conditioned Lip Sync (MiniMax H3 & FastVideo FastH3)
- When both Video and Speech are enabled, creators can toggle **`👄 Lip Sync On`** or **`👄 Lip Sync Off`**.
- **Lip Sync On (Native Audio-Lock Conditioning)**:
  - Speech dialogue is synthesized first via `Ming3TtsPipeline`, producing studio-quality 44.1 kHz audio.
  - The waveform is resampled to 32 kHz and encoded into MiniMax's 32-channel continuous audio latent space (`[1, 32, 2, T]`) using the pure-Rust `BigVGANAudioEncoder` (weights inside `minimax_h3_audio_vae_fp32.safetensors`).
  - During the flow-matching denoising process, video latents attend directly to the speech audio tokens across the Omni-Modal DiT's cross-attention layers.
  - Mouth geometry, jaw movement, and facial visemes in the generated video are frame-accurately aligned with the spoken phonemes.
- **Lip Sync Off**: Video is generated normally with speech dialogue overlaid/mixed post-generation.

---

## Model Weight Policy

> [!IMPORTANT]
> **ONLY `.safetensors` files are permitted** across RTI (runners, backend, frontend, and pipelines).
> Executable and legacy serialization formats (`.ckpt`, `.pt`, `.bin`, `.pth`, `.pickle`) are strictly forbidden to eliminate arbitrary code execution vulnerabilities and ensure predictable memory-mapping behavior.

Model directories are organized under `models/<family>/` (e.g., `models/minimax-h3/`, `models/wan-2.1/`, `models/ltx-video/`).

---

## Local Docker Deployment (Backend & Web App)

RTI uses Docker Compose for local stack deployment.

### Prerequisites
- Docker Desktop with Compose V2 installed and running.

### Commands

Run the management script from PowerShell:

```powershell
# 1. Build local container images (frontend & backend)
.\scripts\deploy-docker.ps1 Build

# 2. Deploy the local stack
.\scripts\deploy-docker.ps1 Deploy

# 3. Check container status
.\scripts\deploy-docker.ps1 Status

# 4. View container logs
.\scripts\deploy-docker.ps1 Logs

# 5. Tear down containers (add -ConfirmDestroy to wipe MongoDB volumes)
.\scripts\deploy-docker.ps1 Destroy -ConfirmDestroy
```

### Endpoints
- **Web App**: `http://localhost:3000` (or `http://<LAN_IP>:3000`)
- **Backend API**: `http://localhost:8081` (or `http://<LAN_IP>:8081`)
- **MongoDB**: `localhost:27017`

Containers bind to `0.0.0.0` and private subnets (`192.168.*`, `10.*`, `172.*`) are supported by CORS and dynamic API routing, allowing access from mobile phones or other PCs on your local network.

---

## Runner: Modes, CLI Options & Usage

The RTI Runner supports both an interactive Desktop GUI and a headless background daemon.

### 1. Runner CLI Commands

```powershell
# Authenticate via browser / mobile PKCE flow:
.\runner\src-tauri\target\release\rti-runner.exe login
# (or use the helper script):
.\scripts\login-runner.ps1

# Clear stored credentials and session from the OS keyring:
.\runner\src-tauri\target\release\rti-runner.exe logout

# Start the runner in Headless CLI mode (no GUI window):
.\runner\src-tauri\target\release\rti-runner.exe --headless

# Start the runner with Automatic Model Unloading enabled:
.\runner\src-tauri\target\release\rti-runner.exe --auto-unload-models

# Combine headless execution with auto-unload:
.\runner\src-tauri\target\release\rti-runner.exe --headless --auto-unload-models
```

### 2. PowerShell Helper Script (`scripts/run-tauri.ps1`)

The runner helper script configures environment variables, configures the MSYS2 GNU toolchain if required, and starts the runner:

```powershell
# Launch Desktop GUI:
.\scripts\run-tauri.ps1

# Launch Headless service:
.\scripts\run-tauri.ps1 -Headless

# Launch with Auto-Unload enabled:
.\scripts\run-tauri.ps1 -AutoUnloadModels

# Launch Headless with Auto-Unload:
.\scripts\run-tauri.ps1 -Headless -AutoUnloadModels
```

### 3. CLI Options Reference

| Flag / Parameter | Environment Variable | Description |
| :--- | :--- | :--- |
| `login`, `--login` | — | Starts local auth listener on port `13337`, opens/displays browser login URL, and securely saves credentials to the OS keyring. |
| `logout`, `--logout` | — | Clears persisted credentials and session data from the OS keyring. |
| `--headless`, `-headless` | — | Runs runner as an unattended background service with no desktop window. |
| `--auto-unload-models`, `-auto-unload-models`, `--unload-models` | `RTI_AUTO_UNLOAD_MODELS=true` | Immediately releases model weights, VRAM, and RAM allocations when idle after a generation completes. |

---

## Automatic Model Unloading ("Auto-Unload")

When running models locally, keeping 40GB+ models resident in GPU VRAM accelerates subsequent runs of the same model (*warm dispatch*). However, when sharing compute with games or desktop tasks, you may want VRAM freed immediately.

Auto-Unload can be toggled through three methods:
1. **CLI / Env Flag**: Pass `--auto-unload-models` or set `$env:RTI_AUTO_UNLOAD_MODELS = "true"`.
2. **Runner Desktop GUI**: Open **Settings** and toggle *"Automatically unload models when not in use"*.
3. **Web App Control Plane**: On the **Runners** page (`/runners`) or inside the **Runner Queue Modal**, click the `⚡ Auto-Unload` pill to switch between `⚡ Auto-Unload: ON` and `🔥 Keep Hot in VRAM`.

---

## Authentication from Mobile / Other LAN Devices

You can log in to a runner running on your PC directly from your phone:

1. Launch `login`:
   ```powershell
   .\scripts\login-runner.ps1
   ```
2. The console displays a URL pointing to your PC's LAN IP (e.g. `http://192.168.x.x:3000/login?runner_callback=http%3A%2F%2F192.168.x.x%3A13337%2Fauth%2Fcallback&...`).
3. Open the link on your mobile browser (connected to the same Wi-Fi).
4. Authenticate via Firebase. Your mobile browser redirects back to the PC's runner listener on port `13337`, completing the PKCE exchange and storing the session in the Windows OS keyring.
5. Launch the runner in headless or GUI mode.

---

## Building from Source

### Prerequisites
- **Rust**: 1.85+ (stable toolchain)
- **Node.js**: v22+ and `pnpm` (v10+)
- **Docker**: Docker Desktop with Compose V2
- **C Compiler**: MSVC Build Tools or MSYS2 UCRT64 (for Windows GNU target)

### Building the Runner Binary
```powershell
# Debug build
cargo build --manifest-path runner/src-tauri/Cargo.toml

# Release build
cargo build --release --manifest-path runner/src-tauri/Cargo.toml
```

### Running Tests
```powershell
# Backend unit & security integration tests (50 tests)
cargo test --manifest-path backend/Cargo.toml

# Frontend typecheck & vitest tests
pnpm --dir frontend check
pnpm --dir frontend test
```
