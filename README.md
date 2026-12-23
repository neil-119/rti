<p align="center">
  <img src="docs/rti-banner.jpg" alt="Real-Time Imagination (RTI) — Your GPU. Your AI Film Studio. Pure Rust." width="100%" />
</p>

# Real-Time Imagination (RTI)

**Turn your own GPU into a private AI film studio, controlled directly from your AI chat app.**

RTI gives your AI agents the power to generate **video, images, music, and voices (including voice cloning)** right on your own hardware. It is **100% free, open source, and built in Rust** — running on **Windows, Mac, and Linux** with zero Python environments to fight. Use it with your favorite AI chat agent, like **OpenAI Codex**, **Anthropic Claude**, or **Google Antigravity**.

---

## Getting Started

RTI has two components:

- **Runner (`runner/`):** Runs on the machine(s) with your GPU and does the actual heavy lifting to generate video, images, music, and voices locally.
- **MCP Server (`worker/` or `server/`):** The lightweight control plane. All of your runners use MCP to coordinate jobs and parallelize work — which means if you have multiple PCs with GPUs, RTI can distribute jobs across **all of them** from a single chat session.

```mermaid
flowchart LR
    Chat["Your AI Chat Agent\n(Codex / Claude / Antigravity)"]
    MCP["RTI MCP Server\n(Signaling & Control Plane)"]
    GPU1["Your GPU Runner #1\n(Pure Rust + CUDA)"]
    GPU2["Your GPU Runner #2\n(Multi-PC Parallelism)"]

    Chat <-->|"Job Coordination & Metadata"| MCP
    MCP <-->|"Job Queue"| GPU1
    MCP <-->|"Parallel Jobs"| GPU2
    Chat <-.->|"Direct Local Media Access"| GPU1
```

### Installation

The easiest way to set up RTI is to **point your AI agent at this repository** (`https://github.com/neil-119/rti`) and ask it to install RTI for you.

#### Option 1 — Use the RTI Cloud MCP Server *(Recommended)*
Fastest way to get started. Free and **community-funded** — responsible use applies. If you use the cloud MCP server, please consider [supporting me on Patreon](#support) to help pay for hosting and ongoing development. With this option, you don't need to self-host the MCP server:
1. Install the **RTI Runner** from GitHub Releases (or build it from `runner/`).
2. Create an account on RTI.
3. Sign in on both your **runner** and your **AI chat agent** (connecting the MCP server and installing [`skills/rti-mcp/SKILL.md`](skills/rti-mcp/SKILL.md) + [`skills/rti-director/SKILL.md`](skills/rti-director/SKILL.md)).

#### Option 2 — Advanced: Self-Host the Control Plane
Best if you have an **air-gapped environment** or want full control over how RTI works. With this option, you host both the **runner** (`runner/`) and the **MCP server** (either on **Cloudflare Workers** in [`worker/`](worker/) or locally via **Docker / Node.js** in [`server/`](server/)).

> [!NOTE]
> **A note on networking:** The MCP server is only the signaling and control plane — your actual media content is **never** streamed through the MCP server. For RTI to work, your runners must be reachable on your local network from whichever device your AI agent is running on. This is automatic on a single PC; if your runners live on separate PCs or you're chatting from your phone or another device, make sure that device has network line of sight (e.g., LAN or VPN) to your runners.

### Start Creating

Once your agent has RTI set up, just prompt it naturally:

> *"Use RTI to generate a 10-second 16:9 video of an astronaut looking out a porthole at a black hole, add an orchestral score, and upscale it to 4K."*

**You're the director — let your imagination fly.** Your agent will figure out how to generate each shot, keep characters consistent, and stitch everything together for you *(Hint: RTI includes built-in continuity, upscaling, and FFmpeg stitching tools to help your agent do this automatically!)*

---

## Capabilities & Supported Models

All models run locally in pure Rust and strictly enforce our **`.safetensors`-only policy** (legacy/unsafe `.ckpt`, `.pt`, `.bin`, `.pth`, and `.pickle` files are blocked at both the server and runner).

| Capability | Model (`.safetensors`) | Highlights |
| :--- | :--- | :--- |
| **Video + Synced Audio** | `minimax-h3-pi-4step-dwd.safetensors` | 4-step Direct Wavelet Decoding (`pi-H3`) synchronized 24 fps video + 32 kHz stereo audio; T2V, I2V, first/last frame, voice lip-sync, and 16–60s continuous MultiDiffusion |
| **4K Video Upscaling** | `seedvr2-3b-int8-convrot.safetensors` | 1-step temporal video & image restoration with custom CUDA Winograd kernels and causal temporal VAE slicing (`batch_size=49`, `temporal_overlap=9`, `tile_size=1024`) |
| **Image Gen & Editing** | `sensenova-u1.6-int8-convrot.safetensors` | VAE-free unified text-to-image + single/multi-reference instruction editing with 4-step & 8-step distilled `.safetensors` LoRAs |
| **Music & Film Scores** | `ace-music-v1-flash.safetensors` *(default)* / `ace-step-1.5-turbo.safetensors` | 48 kHz stereo soundtracks, orchestral scores, and vocal songs (10s to 10 min) with BPM, key, time signature, and lyric control |
| **Voice Cloning & TTS** | `ming-3.0-tts-0.5b.safetensors` | Zero-shot 44.1 kHz voice cloning (CAM++ speaker encoder), prosody controls, and inline tags (`[Laughter]`, `[Sigh]`, `[Breathing]`) |

<details>
<summary><strong>What's under the hood</strong></summary>

- **Zero Python, Pure Rust + Custom CUDA:** Everything runs in a single compiled Rust binary (Candle + custom CUDA kernels). No Conda, no PyTorch, no broken virtualenvs.
- **Custom CUDA Winograd `F(2×2, 3×3)` + Causal Temporal VAE Slicing (SeedVR2):** Keeps VAE VRAM flat regardless of `batch_size`, unlocking rock-steady `batch_size = 49` temporal consistency on 16–32 GB consumer GPUs and DGX Sparks alike.
- **MovieRoll × `pi-H3` Long-Horizon Primitives:** Continuous MultiDiffusion (`16–60s`), `HieraKV`, latent-tail chaining, and automatic pinned boundary-frame cleanup.
- **Load-Time INT8-ConvRot Unrotation & LoRA Fusion:** Group-256 Hadamard unrotation and 4-step/8-step LoRA adapters are algebraically fused at load time for zero per-step overhead.
- **Continuity Profiles & Diegetic-Only Audio Enforcement:** Character/set bibles, forbidden terms, and clean diegetic dialogue tracks enforced before jobs ever hit a GPU, plus inline Generative UI widgets (`take-config`, `take-player`, `sequence-stitcher`).

</details>

---

## Examples

Browse what RTI can generate 100% locally on your own GPUs *(all examples below were directed and tested on **Google Antigravity** with **Gemini Neon**)*:

| Example | Modality | Models Used | Links |
| :--- | :--- | :--- | :--- |
| ***THE LAST ORBIT*** *(2m23s Sci-Fi Short Film)* | Video + Synced Audio + 4K Upscale + Score | `pi-H3`, `SeedVR2`, `SenseNova-U1.6`, `ACE Music V1 Flash` | [Walkthrough & Prompts](examples/the-last-orbit/README.md) · [Watch MP4](examples/the-last-orbit/the_last_orbit.mp4) |
| ***D-Minor Cinematic Symphony*** *(60s Orchestral Score)* | 48 kHz Stereo Music | `ACE Music V1 Flash` | [Walkthrough & Prompt](examples/d-minor-symphony/README.md) · [Listen MP3](examples/d-minor-symphony/d_minor_symphony.mp3) |
| **Keyframe Generation & Editing** | Text-to-Image + Instruction Edit | `SenseNova-U1.6-8B-MoT` | [See Workflow](examples/the-last-orbit/README.md#2-generate--edit-keyframes-rti_generate_image--rti_edit_image) |

### *THE LAST ORBIT* — 16-Shot Black Hole Sci-Fi Short Film
Directed, generated (16 shots of `pi-H3` video + synced audio), scored (`ACE Music V1 Flash`), upscaled to 4K across two GPUs (`SeedVR2`), and stitched **100% locally via RTI's MCP server**.

- **Watch the film:** [`examples/the-last-orbit/the_last_orbit.mp4`](examples/the-last-orbit/the_last_orbit.mp4)
- **Full prompt & workflow breakdown:** [`examples/the-last-orbit/README.md`](examples/the-last-orbit/README.md)

![THE LAST ORBIT Hero Frame](examples/the-last-orbit/hero_black_hole.jpg)

![THE LAST ORBIT 9-Frame Storyboard](examples/the-last-orbit/storyboard_grid.jpg)

### *D-Minor Cinematic Symphony* — Pure-Rust Orchestral Score (`ACE Music V1 Flash`)
A 60-second, 48 kHz stereo orchestral score generated in a single `rti_generate_music` call — zero Python, pure Rust + CUDA:

- **Listen to the track:** [`examples/d-minor-symphony/d_minor_symphony.mp3`](examples/d-minor-symphony/d_minor_symphony.mp3)
- **Full prompt & pipeline breakdown:** [`examples/d-minor-symphony/README.md`](examples/d-minor-symphony/README.md)

![D-Minor Cinematic Symphony Spectrogram](examples/d-minor-symphony/spectrogram.png)

### Pure-Rust Image Generation & Editing (`SenseNova-U1.6-8B-MoT`)
Generated in `19s` and edited in `9s` locally via `rti_generate_image` and `rti_edit_image`:

| `rti_generate_image` (Text-to-Image) | `rti_edit_image` (Instruction Edit) |
| :---: | :---: |
| ![SenseNova Generation](examples/the-last-orbit/sensenova_gen.jpg) | ![SenseNova Edit](examples/the-last-orbit/sensenova_edit.jpg) |

---

## Support

If you find RTI useful, please consider supporting me on **Patreon** to help pay for **cloud MCP server hosting and ongoing development**. Supporters get **access to new models and features two weeks before others** and **priority feature requests** (where feasible) — and your support keeps the free community cloud MCP server running for everyone.

---

## Repository Map

- [`runner/`](runner/) — Pure-Rust / Tauri / CUDA local GPU inference runner (Windows, macOS, Linux)
- [`worker/`](worker/) — Cloudflare Worker MCP Server & Control-Plane (D1 + R2)
- [`server/`](server/) — Self-hosted Node.js/TypeScript Control-Plane, SQLite store, FFmpeg stitcher, and inline widgets
- [`examples/the-last-orbit/`](examples/the-last-orbit/) — Full black hole short film example, storyboard, and prompts
- [`examples/d-minor-symphony/`](examples/d-minor-symphony/) — 60s pure-Rust orchestral film score example (`ACE Music V1 Flash`)
- [`skills/`](skills/) — Portable AI agent skills ([`rti-mcp`](skills/rti-mcp/SKILL.md), [`rti-director`](skills/rti-director/SKILL.md))
- [`docs/`](docs/) — Architecture notes & Rust/CUDA optimization write-ups

---

## Credits & Acknowledgments

RTI stands on the shoulders of an incredible open-source community:

- **Reference Workflows:** Special thanks to [**ComfyUI**](https://github.com/comfyanonymous/ComfyUI) and [**ComfyUI-SeedVR2_VideoUpscaler**](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) — their reference workflows and implementations were immensely helpful when porting these models to run natively in Rust.
- **Core Libraries & Standards:**
  - [**Candle**](https://github.com/huggingface/candle) — Pure-Rust ML tensor & CUDA inference framework
  - [**safetensors**](https://github.com/huggingface/safetensors) — Safe, fast, zero-copy tensor weight format
  - [**Tauri**](https://github.com/tauri-apps/tauri) — Lightweight cross-platform desktop runner shell
  - [**FFmpeg**](https://ffmpeg.org/) — Video/audio muxing, color-accurate encoding, and sequence stitching
  - [**Model Context Protocol (MCP)**](https://modelcontextprotocol.io/) — Open standard connecting AI chat agents to local tools
- **Model Authors:**
  - [**MiniMax (`MiniMax-H3` / `pi-H3`)**](https://huggingface.co/MiniMaxAI) — Synchronized video + audio generation & Direct Wavelet Decoding
  - [**ByteDance Seed (`SeedVR2`)**](https://huggingface.co/ByteDance-Seed) — 1-step diffusion video & image super-resolution
  - [**OpenSenseNova (`SenseNova-U1.6-8B-MoT`)**](https://github.com/OpenSenseNova/SenseNova-U1) ([HuggingFace](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT)) — Unified VAE-free text-to-image & instruction editing
  - [**ACE Music (`ACE Music V1 Flash`)**](https://acemusic.ai) & [**ACE-Step (`ACE-Step 1.5`)**](https://github.com/ace-step/ACE-Step) — 48 kHz stereo music & film score synthesis
  - [**InclusionAI (`Ming-3.0-TTS`)**](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) — Zero-shot 44.1 kHz voice cloning & speech synthesis
