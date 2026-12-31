<p align="center">
  <img src="docs/rti-banner.jpg" alt="Real-Time Imagination (RTI) — Your GPU. Your AI Film Studio. Pure Rust." width="100%" />
</p>

# Real-Time Imagination (RTI)

**Turn your own GPU into a private AI film studio, controlled directly from your AI chat app.**

RTI gives your AI agents the power to generate **video, images, music, and voices (including voice cloning)** right on your own hardware. It is **100% free, open source, and built in Rust** — running on **Windows, Mac, and Linux** with zero Python environments to fight. Use it with your favorite AI chat agent, like **OpenAI Codex**, **Anthropic Claude**, or **Google Antigravity**.

**Table of Contents:**
1. [Getting Started](#getting-started)
2. [Capabilities & Supported Models](#capabilities--supported-models)
3. [Examples](#examples)
4. [Support](#support)
5. [Repository Map](#repository-map)
6. [Credits & Acknowledgments](#credits--acknowledgments)

---

## Getting Started

RTI has two components:

- **Runner (`runner/`):** Runs on the machine(s) with your GPU and does the actual heavy lifting to generate video, images, music, and voices locally.
- **MCP Server (`worker/` or `server/`):** The lightweight control plane. All of your runners use MCP to coordinate jobs and parallelize work — which means if you have multiple PCs with GPUs, RTI can distribute jobs across **all of them** from a single chat session.

```mermaid
flowchart LR
    Chat["Your AI Chat Agent\n(Codex / Claude / Antigravity)"]
    Stdio["rti-runner mcp\n(Local Stdio, Zero Cloud Relay)"]
    Auth["mcp.rti.ai\n(Auth, Terms & Directory REST Only)"]
    GPU1["Your GPU Runner #1\n(LAN HTTP :8787 + Pure Rust)"]
    GPU2["Your GPU Runner #2\n(Multi-PC Parallelism)"]

    Chat <-->|"stdio JSON-RPC"| Stdio
    Stdio <-->|"Direct LAN / VPN HTTP\n(RPC + Refs + 4K MP4s)"| GPU1
    Stdio <-->|"Direct LAN / VPN HTTP"| GPU2
    Stdio -.->|"Auth & Discovery Only"| Auth
    GPU1 -.->|"Auth & Heartbeat Only"| Auth
```

### Installation

The easiest way to set up RTI is to **point your AI agent at this repository** (`https://github.com/neil-119/rti`) and ask it to install RTI for you.

#### Option 1 — Use the RTI Cloud MCP Server *(Recommended)*
Fastest way to get started. Free and **community-funded** — responsible use applies. If you use the cloud MCP server, please consider [supporting me on Patreon](#support) to help pay for hosting and ongoing development. With this option, you don't need to self-host the MCP server:
1. Install the **RTI Runner** from GitHub Releases (or build it from `runner/`).
2. Create an account on RTI.
3. Sign in on both your **runner** and your **AI chat agent** (connecting the MCP server and installing [`skills/rti-mcp/SKILL.md`](skills/rti-mcp/SKILL.md) + [`skills/rti-director/SKILL.md`](skills/rti-director/SKILL.md)).

##### Connecting Your AI Chat Agent (`rti-runner mcp`)

Every major desktop/IDE MCP client (**Google Antigravity**, **OpenAI Codex**, **Claude Code**, **Claude Desktop**, **Cursor**, **VS Code / Copilot**) runs RTI locally over stdio via the same Rust binary you install for your GPU — **no Node.js, no `mcp-remote`, no cloud MCP, and zero prompts/jobs/media touching Cloudflare**:

```json
{
  "mcpServers": {
    "rti": {
      "command": "rti-runner",
      "args": ["mcp"]
    }
  }
}
```

Once connected, `rti-runner mcp` talks **directly to your GPU runners over your LAN or VPN (port `8787`)**. `https://mcp.rti.ai` is used **strictly** for Firebase login, Terms acceptance, and runner directory discovery — **zero WebSockets, zero Durable Objects, zero cloud relay, and zero prompts/jobs/takes/media ever touching Cloudflare**. For completely offline/zero-cloud operation, set `RTI_RUNNER_URLS=http://<ip>:8787` (and optional `RTI_LAN_SECRET`).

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
| **Video + Synced Audio** | `minimax-h3-ref2va-int8-convrot.safetensors` · `minimax-h3-fl2va-int8-convrot.safetensors` · `pi-h3-4step-dwd.safetensors` | Synchronized 24 fps video + 32 kHz stereo audio; full 20-step Base Ref2VA (character/voice reference conditioning), 4-step Direct Wavelet Decoding (`pi-H3`), first/last frame chaining, 16–60s continuous MultiDiffusion, and **H3 Face Fix (`rti_face_fix`)** V2V track-crop-refine-composite for distant/wide-shot faces |
| **LoRA Adapters** | `H3-ANIME-LORA` · `MiniMax-H3-Combat-Base-V2` · `Minimax-h3-Turbo` (4/8-step) · `pi-H3 1.5` (2/4-step DWD) | Swappable `.safetensors` adapters fused cleanly at load time — stepped 2D anime sakuga motion (`H3-ANIME-LORA`), combat hit-reaction choreography (`Combat-Base-V2`), and fast Turbo/DWD distillation |
| **4K Video Upscaling** | `2x_ModernSpanimationV1.safetensors` *(2D Anime)* · `2x-AnimeSharpV4` *(RCAN/RCAN-PU)* · `seedvr2-3b-int8-convrot.safetensors` *(Photoreal / 3D CGI)* | Domain-matched pure-Rust super-resolution: fast **SPAN** & **RCAN** for razor-sharp 2D anime lineart without eye distortion, plus 1-step **SeedVR2** with custom CUDA Winograd kernels & causal temporal VAE slicing (`batch_size=49`) for photorealistic & 3D CGI footage |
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
| ***Ossuary Skeleton Legion*** *(15s 2D Anime Action)* | Ref2VA Anime + Face Fix + 4K SPAN + Score | `MiniMax-H3 Ref2VA`, `H3-ANIME-LORA`, `rti_face_fix`, `SPAN`, `ACE Music V1 Flash` | [Walkthrough & Prompts](examples/ossuary-skeleton-legion/README.md) · [Watch MP4](examples/ossuary-skeleton-legion/ossuary_skeleton_legion.mp4) |
| ***D-Minor Cinematic Symphony*** *(60s Orchestral Score)* | 48 kHz Stereo Music | `ACE Music V1 Flash` | [Walkthrough & Prompt](examples/d-minor-symphony/README.md) · [Listen MP3](examples/d-minor-symphony/d_minor_symphony.mp3) |
| **Keyframe Generation & Editing** | Text-to-Image + Instruction Edit | `SenseNova-U1.6-8B-MoT` | [See Workflow](examples/the-last-orbit/README.md#2-generate--edit-keyframes-rti_generate_image--rti_edit_image) |

### *THE LAST ORBIT* — 16-Shot Black Hole Sci-Fi Short Film
Directed, generated (16 shots of `pi-H3` video + synced audio), scored (`ACE Music V1 Flash`), upscaled to 4K across two GPUs (`SeedVR2`), and stitched **100% locally via RTI's MCP server**.

- **Watch the film:** [`examples/the-last-orbit/the_last_orbit.mp4`](examples/the-last-orbit/the_last_orbit.mp4)
- **Full prompt & workflow breakdown:** [`examples/the-last-orbit/README.md`](examples/the-last-orbit/README.md)

![THE LAST ORBIT Hero Frame](examples/the-last-orbit/hero_black_hole.jpg)

![THE LAST ORBIT 9-Frame Storyboard](examples/the-last-orbit/storyboard_grid.jpg)

### *Ossuary Skeleton Legion* — 2D Dark-Fantasy Anime Action (`Ref2VA` + `H3-ANIME-LORA` + `rti_face_fix` + `SPAN` 4K)
A 15-second original-IP 2D anime action sequence generated with 20-step Base **MiniMax-H3 Ref2VA** and stepped **`H3-ANIME-LORA`**, scored with **`ACE Music V1 Flash`**, refined on distant character faces with pure-Rust **H3 Face Fix (`rti_face_fix`)**, and upscaled to 4K with pure-Rust **SPAN (`2x_ModernSpanimationV1.safetensors`)**:

- **Watch the sequence:** [`examples/ossuary-skeleton-legion/ossuary_skeleton_legion.mp4`](examples/ossuary-skeleton-legion/ossuary_skeleton_legion.mp4)
- **Full prompt & workflow breakdown:** [`examples/ossuary-skeleton-legion/README.md`](examples/ossuary-skeleton-legion/README.md)

![Ossuary Skeleton Legion Hero Frame](examples/ossuary-skeleton-legion/hero_ossuary_legion.jpg)

![Ossuary Skeleton Legion 9-Frame Storyboard](examples/ossuary-skeleton-legion/storyboard_grid.jpg)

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
- [`packages/`](packages/) — Shared TypeScript packages for `worker/` and `server/`: control-plane routes, auth & MCP tool execution (`core`), plus types, tool schemas & model catalog (`protocol`)
- [`examples/the-last-orbit/`](examples/the-last-orbit/) — Full black hole short film example, storyboard, and prompts
- [`examples/ossuary-skeleton-legion/`](examples/ossuary-skeleton-legion/) — Original 2D anime action example (`Ref2VA`, `H3-ANIME-LORA`, `rti_face_fix`, `SPAN` 4K)
- [`examples/d-minor-symphony/`](examples/d-minor-symphony/) — 60s pure-Rust orchestral film score example (`ACE Music V1 Flash`)
- [`skills/`](skills/) — Portable AI agent skills ([`rti-mcp`](skills/rti-mcp/SKILL.md), [`rti-director`](skills/rti-director/SKILL.md))
- [`docs/`](docs/) — Architecture notes & Rust/CUDA optimization write-ups
- [`infra/`](infra/) — Terraform for deploying the MCP server to Cloudflare ([setup guide](infra/cloudflare/README.md))
- [`scripts/`](scripts/) — Local Docker, DGX & Rancher deployment, runner launch & login, and model test scripts (mostly PowerShell)
- [`website/`](website/) — Static RTI landing page (HTML + image assets)

---

## Credits & Acknowledgments

RTI stands on the shoulders of an incredible open-source community:

- **Reference Workflows:** Special thanks to [**ComfyUI**](https://github.com/comfyanonymous/ComfyUI), [**ComfyUI-SeedVR2_VideoUpscaler**](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler), and [**spandrel (`chaiNNer-org`)**](https://github.com/chaiNNer-org/spandrel) — their reference workflows and architecture implementations were immensely helpful when porting these models to run natively in Rust.
- **Core Libraries & Standards:**
  - [**Candle**](https://github.com/huggingface/candle) — Pure-Rust ML tensor & CUDA inference framework
  - [**safetensors**](https://github.com/huggingface/safetensors) — Safe, fast, zero-copy tensor weight format
  - [**Tauri**](https://github.com/tauri-apps/tauri) — Lightweight cross-platform desktop runner shell
  - [**FFmpeg**](https://ffmpeg.org/) — Video/audio muxing, color-accurate encoding, and sequence stitching
  - [**Model Context Protocol (MCP)**](https://modelcontextprotocol.io/) — Open standard connecting AI chat agents to local tools
- **Model & Adapter Authors:**
  - [**MiniMax (`MiniMax-H3`)**](https://huggingface.co/MiniMaxAI) — Synchronized video + audio generation & 3D Video/Audio VAEs
  - [**Lakonik (`pi-H3 1.5`)**](https://huggingface.co/Lakonik) — 2-step & 4-step Direct Wavelet Decoding (DWD) adapters
  - [**LightX2V (`Minimax-h3-Turbo`)**](https://huggingface.co/lightx2v/Minimax-h3-Turbo) — 4-step & 8-step Ref2VA / FL2VA distilled Turbo LoRAs
  - [**JOKER141 (`H3-ANIME-LORA` & `MiniMax-H3-Combat-Base-V2`)**](https://huggingface.co/JOKER141) — 2D anime sakuga motion & combat hit-reaction LoRA adapters
  - [**AshtakaOOf (`safetensored-upscalers` / `2x_ModernSpanimationV1` SPAN)**](https://huggingface.co/AshtakaOOf/safetensored-upscalers) — Fast, crisp 2D anime super-resolution weights in `.safetensors`
  - [**Kim2091 (`2x-AnimeSharpV4` RCAN / RCAN-PU)**](https://huggingface.co/Kim2091/2x-AnimeSharpV4) — H.264-trained anime video super-resolution weights in `.safetensors`
  - [**ByteDance Seed (`SeedVR2`)**](https://huggingface.co/ByteDance-Seed) — 1-step diffusion video & image super-resolution for photoreal & 3D CGI
  - [**OpenSenseNova (`SenseNova-U1.6-8B-MoT`)**](https://github.com/OpenSenseNova/SenseNova-U1) ([HuggingFace](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT)) — Unified VAE-free text-to-image & instruction editing
  - [**ACE Music (`ACE Music V1 Flash`)**](https://acemusic.ai) & [**ACE-Step (`ACE-Step 1.5`)**](https://github.com/ace-step/ACE-Step) — 48 kHz stereo music & film score synthesis
  - [**InclusionAI (`Ming-3.0-TTS`)**](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) — Zero-shot 44.1 kHz voice cloning & speech synthesis
