# Real-Time Imagination (RTI)

**Turn your own GPU into a private AI film studio — controlled directly from your AI chat app.**

![THE LAST ORBIT — Made 100% locally with RTI](examples/the-last-orbit/hero_black_hole.jpg)

> **See a full 4-minute short film made with RTI:** Watch [`examples/the-last-orbit/the_last_orbit.mp4`](examples/the-last-orbit/the_last_orbit.mp4) and read [how we made the story shot-by-shot](examples/the-last-orbit/README.md).

---

## Explain It Like I'm 5 (What Is RTI?)

Think of making a movie with two parts:

1. **The Director's Desk (The MCP Server — `worker/` or `server/`):**
   This is the lightweight brain that talks to your AI chat app (Antigravity, Claude, Cursor, ChatGPT, Codex, etc.) using the **Model Context Protocol (MCP)**. It keeps track of your characters, queues up shots, remembers your takes, and hands you playable videos and images right inside chat. It runs either **on Cloudflare Workers** (serverless at the edge, with D1 + R2) or **locally in Docker / Node.js**.

2. **The Studio Crew (The Local GPU Runner — `runner/`):**
   This is a single, fast **pure-Rust** app that runs on your own machine with an NVIDIA GPU (or a cluster of GPUs like DGX Sparks). It polls the MCP Server for jobs, runs the actual AI models locally on your hardware, and uploads finished videos, music, voices, and images back to your chat. **No Python environments, no Conda headaches, and no unsafe `.ckpt`/`.pickle` files.**

```mermaid
flowchart LR
    Chat["Your AI Chat App\n(Antigravity / Claude / Cursor)"]
    MCP["RTI MCP Server\n(Cloudflare Worker or Local Node.js)"]
    GPU1["Local GPU Runner #1\n(Rust + CUDA / Candle)"]
    GPU2["Local GPU Runner #2\n(e.g. DGX Spark)"]

    Chat <-->|"MCP Tools & Inline Widgets"| MCP
    MCP <-->|"Outbound HTTPS Job Queue + R2 Assets"| GPU1
    MCP <-->|"Parallel Multi-GPU Rendering"| GPU2
```

---

## Fastest Way to Install: Point Your AI Agent at This Repo

You don't need to manually wire everything up. Just open your AI coding agent (Antigravity, Claude Code, Cursor, Codex, etc.) and paste:

> **"Clone `https://github.com/neil-119/rti` and set up RTI on this machine: install the `skills/rti-mcp/SKILL.md` and `skills/rti-director/SKILL.md` skills, start the MCP server (local Docker via `scripts/deploy-docker.ps1` or Cloudflare Worker in `worker/`), build the Rust runner in `runner/`, and help me download the `.safetensors` models my GPU supports."**

Once connected, just talk to your agent normally:
- *"Check which GPUs and models are online."*
- *"Generate a 16:9 image of an astronaut looking at a black hole, then edit the suit to cobalt blue with a 409-V patch."*
- *"Animate that image into a 10-second 24fps clip with synced dialogue, upscale it to 4K with SeedVR2, and stitch it with an orchestral score."*

---

## Visual Examples (100% Local Pure-Rust Output)

### 26-Shot Short Film: *THE LAST ORBIT*
Generated with `pi-H3` 4-step DWD (video + synced audio), scored with `ACE-Step 1.5`, upscaled to 4K with `SeedVR2`, and stitched via `rti_stitch_takes`.

![THE LAST ORBIT Storyboard](examples/the-last-orbit/storyboard_grid.jpg)

### Pure-Rust Image Generation & Editing (`SenseNova-U1.6-8B-MoT`)
Generated in `19s` and edited in `9s` on a single GPU using `rti_generate_image` and `rti_edit_image` (zero Python, strictly `.safetensors`):

| `rti_generate_image` (Text-to-Image) | `rti_edit_image` (Instruction Edit) |
| :---: | :---: |
| ![SenseNova Generation](examples/the-last-orbit/sensenova_gen.jpg) | ![SenseNova Edit](examples/the-last-orbit/sensenova_edit.jpg) |

---

## What's Actually Novel in RTI?

RTI isn't just a Rust port of ComfyUI graphs. Under the hood, we built several custom systems to make local AI filmmaking fast, steady, and safe:

- **Zero-Python, Pure-Rust + Custom CUDA Inference:** Every model — video, audio, music, voice cloning, image editing, and 4K super-resolution — runs directly in a compiled Rust binary using Candle and custom CUDA kernels. No Python, no PyTorch, no broken virtualenvs.
- **Custom CUDA Winograd `F(2×2, 3×3)` + Causal Temporal VAE Slicing for SeedVR2:** We wrote custom NTHWC BF16 Winograd, GroupNorm, and 3D Pixel-Shuffle CUDA kernels plus exact causal temporal VAE slicing (`split_size = 4` pixel frames / `1` latent frame). That keeps VAE VRAM constant even at `batch_size = 49` with raised-cosine temporal overlap (`temporal_overlap = 9`), fixing the classic frame-to-frame face shimmer on consumer 16–32 GB GPUs and DGX Sparks alike.
- **MovieRoll × `pi-H3` Long-Horizon Video Primitives:** Supports 4-step Direct Wavelet Decoding (`pi-H3` DWD) with automatic pinned boundary-frame cleanup, continuous MultiDiffusion (`16–60s`), `HieraKV` shallow-block attention, and latent-tail chaining for seamless multi-shot continuations.
- **Native `.safetensors`-Only INT8-ConvRot + Load-Time LoRA Fusion:** Unsafe executable model formats (`.ckpt`, `.pt`, `.bin`, `.pth`, `.pickle`) are rejected at both the MCP server and runner. For quantized models (`INT8-ConvRot` with group-256 Hadamard rotations), RTI algebraically fuses unrotation and 4-step/8-step LoRA adapters at load time for zero runtime overhead.
- **Continuity Profiles & Diegetic-Only Audio Policy:** The MCP server enforces character/set bibles, forbidden terms, and `diegetic_only` audio rules before jobs ever hit the GPU, so multi-shot stories stay visually consistent and dialogue tracks stay clean for score ducking.
- **Serverless Edge MCP Server + Multi-GPU Pool:** The MCP control-plane runs on **Cloudflare Workers** (`worker/`, backed by D1 + R2) or local Docker (`server/`), letting any number of home GPUs or DGX Sparks pull jobs over outbound HTTPS with no open inbound firewall ports.
- **Chat-First Generative UI Widgets:** Built-in MCP widgets (`take-config`, `take-player`, `sequence-stitcher`) let you preview, trim, and stitch directly inside your AI chat interface.

---

## Supported Models (`.safetensors` Only)

| Modality | Model | What It Does |
| :--- | :--- | :--- |
| **Video + Synced Audio** | `minimax-h3-pi-4step-dwd.safetensors` | 24 fps video + 32 kHz stereo audio in 4 steps (T2V, I2V, first/last frame, voice lip-sync) |
| **4K Video Upscaling** | `seedvr2-3b-int8-convrot.safetensors` | 1-step temporal video/image restoration (`batch_size=49`, `temporal_overlap=9`, `tile_size=1024`) |
| **Image Gen & Editing** | `sensenova-u1.6-int8-convrot.safetensors` | VAE-free unified text-to-image + single/multi-reference editing (4-step / 8-step LoRAs) |
| **Music & Film Scores** | `acestep-v15-turbo.safetensors` | 48 kHz stereo scores & vocal tracks (10s to 10 min) with BPM, key, and lyric control |
| **Voice Cloning & TTS** | `ming-3.0-tts-0.5b.safetensors` | Zero-shot 44.1 kHz voice cloning with CAM++ speaker encoder & prosody controls |

---

## Manual Setup (If You Prefer DIY)

### 1. Run the MCP Server
- **Cloudflare Workers (Serverless Edge):**
  ```bash
  pnpm --dir worker install
  pnpm --dir worker test
  pnpm --dir worker deploy
  ```
  See [`worker/wrangler.toml`](worker/wrangler.toml) and [`worker/schema.sql`](worker/schema.sql) for D1 + R2 bindings.
- **Local Docker Compose (includes FFmpeg stitching):**
  ```powershell
  .\scripts\deploy-docker.ps1 Build
  .\scripts\deploy-docker.ps1 Deploy
  ```

### 2. Build & Run the Local GPU Runner
```bash
cargo build --release --manifest-path runner/src-tauri/Cargo.toml --no-default-features --bin rti-runner
# Add `--features cuda` on NVIDIA GPU machines
```

### 3. Connect Your AI Harness
Point your MCP client at your server's `/mcp` endpoint (`https://mcp.<your-domain>/mcp` or `http://localhost:8081/mcp`) and install the agent skills in [`skills/rti-mcp/SKILL.md`](skills/rti-mcp/SKILL.md) and [`skills/rti-director/SKILL.md`](skills/rti-director/SKILL.md).

---

## Repository Map

- [`worker/`](worker/) — Cloudflare Worker MCP Server & Control-Plane (D1 + R2)
- [`server/`](server/) — Local Node.js/TypeScript Control-Plane, SQLite store, FFmpeg stitcher, and inline widgets
- [`runner/`](runner/) — Pure-Rust / Tauri / CUDA local GPU inference runner
- [`examples/the-last-orbit/`](examples/the-last-orbit/) — Full black hole short film example, storyboard, and prompts
- [`skills/`](skills/) — Portable AI agent skills (`rti-mcp`, `rti-director`)
- [`docs/`](docs/) — Architecture notes & Rust/CUDA optimization deep-dives
- [`scripts/`](scripts/) — Local Docker, runner login, and DGX Spark helper scripts
