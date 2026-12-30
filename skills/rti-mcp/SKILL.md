---
name: rti-mcp
description: >-
  Use this skill whenever an agent needs to connect to, inspect, or operate the
  RTI MCP Server to discover online local GPU runners, browse supported
  .safetensors models, generate synchronized video/audio/voice/keyframe takes,
  stitch multi-shot sequences, or render chat-native Generative UI widgets.
---

# RTI MCP Server Skill

The **RTI MCP Server** (`rti-mcp-server`, MCP protocol `2024-11-05`) is a
chat-first control-plane that bridges AI chat harnesses to local GPU desktop or
headless runners (`rti-runner`) for media generation and editing.

**Core operating rules:**
1. **Stay in chat**: Generate, monitor, extend, stitch, and preview media
   entirely inside the chat interface via MCP tools, resources, asset links, and
   inline Generative UI widgets (`rti_render_widget`). Do **not** direct users
   to open `/widgets/*` browser pages or standalone studio tabs.
2. **Strict `.safetensors`-only policy**: Only `.safetensors` checkpoints,
   embeddings, VAEs, and tensors are permitted. Never pass or recommend
   `.ckpt`, `.pt`, `.bin`, `.pth`, `.pickle`, or raw Python pickle weights.
3. **Disable MiniMax-H3 background music by default — use ACE Music V1 Flash for all music**:
   Always set `non_diegetic_music: N/A` (the exact official syntax from
   MiniMax-H3's prompt guide; also set `overall_soundscape: N/A` on silent
   space/title shots) on MiniMax-H3 video prompts, or attach a Continuity
   Profile with `audio_policy: "diegetic_only"`. Generate cohesive musical
   scores and songs with **`rti_generate_music`** (`ace-music-v1-flash.safetensors`, default, or `ace-step-1.5-turbo.safetensors`)
   and mix them under the stitched sequence via `rti_stitch_takes`
   (`score_audio_asset_id`, `normalize_audio: true`, `ducking: true`).
4. **Guide the user through Pre-Production Asset Intake & Model Choice (`Ref2VA` vs `pi-H3 1.5`)**:
   - **Proactively prompt for missing materials before rendering:** Before starting a multi-shot video, check whether the user supplied (a) **character bust screenshots/refs** (cropped to equal head scale, plus any iconic group/prop refs), (b) **5–15s SFX-free voice-cloning audio clips** per speaker matching the desired emotional register, (c) **target art style & environment reference**, (d) **optional music reference clip/timestamp** for ACE Music V1 Flash, and (e) **delivery specs** (HD vs. 4K SeedVR2 upscale, intro/disclaimer `title_card` bumpers, subtitle language, and last-frame chaining plan). Prompt concisely for anything missing so the first cut lands cleanly.
   - Need **native `<Audio 1..3>` voice cloning, lip-sync, or multi-image `<Picture 1..9>` character consistency**? Use **`minimax-h3-ref2va-turbo-4step-int8.safetensors`** (fast 4-step 768p Turbo) or **`minimax-h3-ref2va-turbo-8step-int8.safetensors`** (higher fidelity 8-step v1.1 Turbo) with the strict 6-section Ref2VA prompt format.
   - **Ref2VA anti-paper-doll & sakuga directing checklist (empirically verified):**
     - Pass **tight, equal-head-scale bust portrait refs** (match head/eye/shoulder pixel proportion across characters; state equal stature symmetrically e.g. `"two tall fighters of identical height"`). Never use stiff full-body A-pose studio cutouts (which sticker-paste front-facing poses and can leak the plain studio backdrop into a cut). Mark environment plates `partially_preserved` in `retention_analysis:`.
     - Respect the **`32×32` px DiT patch limit on tiny props + explicit 3D Z-order** (playing cards, coins, knives inflate into poster-sized objects in wide/medium shots or wedged tightly between close-up faces even at `1280×704` / `1344×768`): describe flying small projectiles as **razor-thin glowing energy streaks / darts**; frame card/prop blocks slightly wider chest-up anchoring real-world scale (`"small compact real-life poker-sized card, smaller than palm, held low at chest height with both faces unobstructed"`); and state **explicit foreground-to-background Z-order** (`"steel blade clearly in the close foreground crossing IN FRONT OF the card"`) so depth ordering never inverts.
     - Use **tight-cut sakuga grammar, flash-step vanishes & physically airtight tether/pull choreography** (never hold wide "Naruto run" sprint cycles, empty air-slashes, unearned knockback recoil, spinning tether hula-hoop loops, or push-rod physics where a tether extends *away* from the impact wall): replace sprints with `0.35s` kick-off → flash-step vanish → scorched-stone wake; for pulling a tethered target into a wall, use **pure pull-past-sidestep physics** (caster yanks one straight strand toward themselves → target rockets along the pull vector in `0.35–0.50s` → caster sidesteps → target smashes into the wall behind them); keep melee focused on real steel-spark contact; keep summoned armies hidden in `[Shot 1]` until *after* the summon command; and specify `"standing completely still, rigid, and motionless"` for background armies during dialogue standoffs.
     - **Default to last-frame continuation (`rti_extract_continuation` -> `first_frame_path`) on continuous scenes — and know when NOT to chain:** Whenever Shot `N+1` continues the same action clash, weapon/prop contact, crater aftermath, or spatial layout from Shot `N`, **always chain from Shot `N`'s clean final frame** via `rti_extract_continuation` -> `first_frame_path` (plus `reference_audio_tail_path` for continuous SFX/ambience) **together with** canonical `reference_image_paths` bust/set plates, and pass `dedup_first_frame: true` in `rti_stitch_takes` (`first_frame_path` becomes `<Picture 1>`, `reference_image_paths[0..]` shift to `<Picture 2..>`). **Omit `first_frame_path`** on intentional hard cuts AND whenever the set geometry changed (e.g., never chain a crater encirclement shot from an earlier flat-floor shot — render pure Ref2VA directly with the crater!). Also inspect `0.0–0.6s` of chained takes for edge pop-ins (trim head cleanly if needed), and **never** pin an external `SenseNova-U1.6` image as `first_frame_path` on character close-ups/dialogue.
     - **Generate transitory bridge clips instead of manual wipes/fades:** Never use manual FFmpeg wipes (`smoothleft`, `wipeleft`) or `fadeblack` dips to mask missing story beats, and never cut to a character in an unexplained physical state (e.g., rising from a crouch/rubble without first showing them dodge/fall/land, or jumping from an explosion to a calm close-up without showing dust settle). Audit every `Clip N end → Clip N+1 start` seam and generate dedicated transitory beats or `5.17s` pure-action (`reference_audio_paths: None`) bridge clips so every physical state has its visible cause on screen and every seam is a crisp theatrical hard cut (`transition: "cut"`).
     - **Multi-GPU parallel seed rolling, ACE Music V1 Flash reference listening & surgical FFmpeg editorial tricks:**
       - Fan out independent takes — and **2 parallel seeds on tricky physics/tether shots** — across online GPU runners via `rti_list_runners` + direct LAN/VPN HTTP asset staging (`rti_prepare_webrtc_upload` → `PUT http://<runner>:8787/assets/<id>` with `normalize_audio_32k: true`, or auto-uploaded local paths on `rti_generate_take`); zero media bytes ever touch Cloudflare.
       - For music (`rti_generate_music`), **always prefer `ace-music-v1-flash.safetensors` FIRST**, listen directly to any user reference track via `read_file` to match BPM/half-time feel/key/vocal texture, and audition 2–3 fast takes before locking the score.
       - **Save GPU re-renders with native MCP stitching & inspection tools:** Use `rti_inspect_take(start_sec, end_sec, burn_timestamps: true)` to pinpoint brief 3–6 frame glitches or pop-ins directly on the GPU runner. Fix flash-wedged glitches directly in `rti_stitch_takes` by listing the same `asset_id` twice with `trim_end` before the glitch and `trim_start` after it; add silent disclaimer/title bumpers via `clips: [{ type: "title_card", duration_sec, title, body, bg_color }]` (zero `loudnorm`); align music with `score_start_sec` (`adelay`) & `score_trim_start_sec` (`atrim`); and smooth loud explosion seams with per-clip `fade_in_sec`/`fade_out_sec`. `rti_stitch_takes` enforces strict broadcast CFR 24 fps H.264 High L4.1 + `48 kHz` AAC automatically. For 4K 16:9 delivery (`3840×2160`), upscale with pure-Rust **SeedVR2** (`rti_upscale_take`, `batch_size: 49`, `temporal_overlap: 9`, `tile_size: 1024`, `color_fix: "wavelet"`), optionally splitting long masters across multiple GPU nodes in parallel.
     - **Swappable `.safetensors` LoRAs (`loras` param):** Always inspect `available_loras` via `rti_list_runners` first. Supported adapters:
       | LoRA File | Best For | Strength | Triggers |
       | :--- | :--- | :--- | :--- |
       | `minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors` | Ref2VA speed & polish | `0.85` (action)–`1.0` | *(none)* |
       | `H3_Combat_V2.safetensors` | Fight velocity & hit reactions | `0.5–0.8` | empty / `prfight2` / `prfight2, prfin1` |
       | `H3_COMBAT_V3.safetensors` | Latest Combat V3 action booster | `0.5–0.8` | `prfight2` / `prfin1` |
       | `h3_anime_lora.safetensors` | **Essential for 2D anime speed, sakuga energy & style** | `0.55` (8-step Arm E); on 20-step Base **step-gated `0.65 [0..12)` → `0.25 [12..20)`** | *(none — zero trigger)* |
       If an optimal LoRA is not installed (or the runner returns `LORA_NOT_INSTALLED`), **prompt the user to install it from the RTI Runner UI (LoRAs / Action & Anime Pack)** or confirm retrying without it.
     - **Two Proven MiniMax-H3 Anime Presets:**
       - **Fast 8-Step (`~16 min / 10s`, Arm E fused stack):** `turbo_8step_v1.1 @ 0.85` + `H3_Combat_V2 @ 0.65` + `h3_anime_lora @ 0.55` across all 8 steps (no `start_step`/`end_step`), `video_shift: 12.0`, `audio_shift: 3.0`, `sampler: "euler"`, `steps: 8`. Do NOT drop Turbo during steps `0..5` of an 8-step Ref2VA run.
       - **Full-Quality Base 20-Step (`1280×704`, best anime speed, biomechanics, clean cel-shading & voice timbre):** **Always run `h3_anime_lora.safetensors` step-gated (`0.65` on high-noise steps `0..12` → `0.25` on low-noise steps `12..20`) ONLY** for anime (zero trigger word, NO Turbo, NO Combat LoRA needed), `steps: 20`, `sampler: "res_multistep"`, `video_shift: 12.0`, `audio_shift: 3.0`. Real-time playback A/B testing proved `h3_anime_lora` delivers a huge boost in snappy anime motion velocity over zero-LoRA Base, while stepping down to `0.25` on low-noise steps `12..20` suppresses the flat-LoRA embossed/bezel hatching artifact so it is virtually unnoticeable at 24 fps.
     - **High-speed micro-cut density & beat-time budget:** Never stretch one knockback, jump, smoke flyby, or counter across `2+` seconds of a `5–6.5s` clip (causes slow-motion floating). Pack **`3–4` rapid micro-cuts (`0.8–1.3s` per action beat, `0.35–0.6s` per impact/burst)** inside every combat clip, trim dead tail frames via `trim_start`/`trim_end` on non-dialogue action shots when stitching, and **omit speech/ref-audio on urgent combat counters** (always finish physical strikes before spoken dialogue begins).
     - Use **strictly positive-only phrasing** (never write negated visual terms like `"no tail"`, `"no extra people"`, `"zero distortion"`, and never mention `"typography"`/`"text"` on clean background plates — named concepts leak directly into pixels).
     - **Single-speaker `<Audio 1>` isolation, register matching, single-pass stitch & QA gate:** Render each speaker's dialogue in separate shots with the active speaker alone as `<Audio 1>` (`reference_audio_paths: [speaker_wav]`, true `32 kHz` stereo `<= 15s`; stage directly to the runner over LAN/VPN HTTP via `rti_prepare_webrtc_upload` (`normalize_audio_32k: true`) or pass local file paths directly on `rti_generate_take` — zero media bytes ever touch Cloudflare!) and match scripted vocal energy to the ref's register (hushed ref → whispered lines, never shouting). Render pure-action & transitory bridge shots with zero reference audio (`reference_audio_paths: None`). Always pass explicit 32px-aligned `width`/`height` (`1280`×`704` or `1344`×`768`) on `rti_generate_take`, run `rti_inspect_take` on every shot (contact sheet + audio preview + `motion_yavg`) before stitching, and burn in post-production dialogue captions via `rti_stitch_takes`'s `subtitles` array (never rely on AI-rendered text).
   - Need the **fastest video without voice cloning** (T2VA / I2VA / FL2VA / 16–60s MovieRoll)? Use **`minimax-h3-pi-4step-dwd-int8.safetensors`** (or `2step`) with the strict `integrated_multimodal_description` + alignment header prompt format. Do **not** pass `reference_audio_path` or `reference_image_paths` to `pi-H3`.
5. **Story-driven hard cuts & transitory bridge clips (no manual wipe/fade masks)**: Stitch multi-shot
   sequences using crisp theatrical hard cuts (`transition: "cut"` with
   `dedup_first_frame: true` on chained I2VA takes and `trim_start`/`trim_end`
   to strip any black leader/tail frames). Generate transitory bridge clips for
   missing physical state changes rather than masking abrupt cuts with
   `smoothleft`/`wipeleft`/`fadeblack`; reserve `dissolve` strictly for
   intentional time-passage montages on non-dark shots.

---

## 1. Supported Capabilities & `.safetensors` Model Catalog

Query live capabilities via `rti_get_model_catalog` or resource `rti://catalog`.

| `model_id` | Family | Quantization | Capabilities |
| :--- | :--- | :--- | :--- |
| `minimax-h3-pi-4step-dwd-int8.safetensors` *(default fast video)* | Lakonik pi-H3 1.5 4-Step DWD | INT8 ConvRot base + 4-step DWD adapter | `4-step-dwd-video-audio` (fastest video+audio **without** voice cloning, skips 36-layer Video VAE), `first-last-frame-conditioning`, `multidiffusion-long-take` |
| `minimax-h3-pi-2step-dwd-int8.safetensors` *(ultra-fast draft)* | Lakonik pi-H3 1.5 2-Step DWD | INT8 ConvRot base + 2-step DWD adapter | `2-step-dwd-video-audio` (~10× faster previs/drafts, skips 36-layer Video VAE) |
| `minimax-h3-ref2va-turbo-4step-int8.safetensors` *(default voice clone & refs)* | LightX2V MiniMax-H3 Ref2VA Turbo 4-Step | INT8 ConvRot Ref2VA + BF16 4-step v1.0 768p LoRA | `reference-to-video-audio` (`<Picture 1..9>`, `<Audio 1>`), `native-voice-cloning`, `reference-voice-lipsync`, `768p-turbo-4step` |
| `minimax-h3-ref2va-turbo-8step-int8.safetensors` *(high-fidelity voice clone)* | LightX2V MiniMax-H3 Ref2VA Turbo 8-Step | INT8 ConvRot Ref2VA + BF16 8-step v1.1 768p LoRA | `reference-to-video-audio`, `native-voice-cloning`, `reference-voice-lipsync`, `768p-turbo-8step`, `high-fidelity-cinema` |
| `minimax-h3-fl2va-int8.safetensors` | MiniMax H3 Video+Audio (T2VA / FL2VA) | INT8 ConvRot bundle | `text-to-video-audio` (24 fps video + 32 kHz stereo audio), `first-last-frame-conditioning`, `native-speech-audio` |
| `minimax-h3-ref2va-int8.safetensors` | MiniMax H3 Ref2VA Multi-Reference | INT8 ConvRot bundle | `reference-to-video-audio` (`<Picture 1..9>`, `<Audio 1>`), `reference-voice-lipsync`, `native-speech-audio` |
| `minimax-h3-fastvideo-8step.safetensors` | FastVideo FastH3 8-Step Distilled | INT8 Distilled | `fast-text-to-video-audio`, `rapid-prototyping` |
| `wan-2.1-t2v-14b-fp8.safetensors` | Wan 2.1 14B Cinema | FP8 Scaled | `high-resolution-video`, `complex-motion` |
| `ace-music-v1-flash.safetensors` *(default music)* | ACE Music V1 Flash | BF16 Looped Qwen3.5-2B LM + FlowText2Music DiT + EAR_VAE2 | `text-to-music` (5s–600s, 48 kHz stereo), `instrumental-score`, `vocal-song-synthesis`, `streaming-windows` |
| `ace-step-1.5-turbo.safetensors` *(alternate music)* | ACE-Step 1.5 Turbo Music Generator | BF16 Turbo DiT + Qwen3-0.6B + FP32 Oobleck VAE | `text-to-music` (10s–600s, 48 kHz stereo), `instrumental-score`, `vocal-song-synthesis`, `reference-timbre-conditioning` |
| `seedvr2-3b-int8-convrot.safetensors` *(photoreal / 3D CGI upscaler)* | SeedVR2 3B Video & Image Super-Resolution (`Comfy-Org/SeedVR2`) | INT8 ConvRot 3B NaDiT + FP16 3D Causal EMA VAE | `video-super-resolution`, `image-super-resolution`, `1-step-diffusion-restoration`, `wavelet-color-fix` — **best for photorealistic, live-action & 3D CGI** (avoid on 2D anime eyes!) |
| `span-modern-spanimation-2x.safetensors` *(preferred 2D anime upscaler)* | SPAN Anime (`AshtakaOOf/safetensored-upscalers`, `2x_ModernSpanimationV1.safetensors`) | F32 fused Conv3XC SPAN (15 MB) | `anime-video-super-resolution`, `anime-image-super-resolution`, `2d-cel-lineart-preservation`, `fast-span-sr` — **preferred default for 2D anime & cel-shaded animation** (~1.3s/frame on DGX Spark, ~100× faster than SeedVR2, clean anime eyes, zero speckles!). Also supports `2x_AniSD_AC_G6i2b_SPAN_190K.safetensors` & `4x_SPANkendata.safetensors`. |
| `animesharp-v4-fast.safetensors` / `2x-AnimeSharpV4_RCAN.safetensors` *(optional alternative 2D anime upscaler)* | Kim2091 2x-AnimeSharpV4 (RCAN / RCAN-PU) | BF16/F32 RCAN (31 MB) | `anime-video-super-resolution`, `h264-decompression-sr` — optional pure-Rust alternative for users who want to experiment beyond SPAN (~5–19s/frame on DGX Spark; gentler on blurry distant source smudges; note `Fast_RCAN_PU` BF16 can show a faint grid on flat skin tones). |
| `seedvr2-7b-int8-convrot.safetensors` / `seedvr2-7b-sharp-int8-convrot.safetensors` | SeedVR2 7B / 7B-Sharp Studio Super-Resolution | INT8 ConvRot 7B NaDiT + FP16 3D Causal EMA VAE | `high-fidelity-video-upscaling`, `crisp-detail-restoration`, `1-step-diffusion-restoration` |
| `ming-3.0-tts-0.5b.safetensors` | Ming 3.0 TTS Voice Synth | FP16 | `zero-shot-voice-cloning`, `44.1khz-speech-synthesis` |
| `sensenova-u1.6-int8-convrot.safetensors` *(default image gen/edit)* | SenseNova-U1.6 8B MoT (`NEO-unify`, Apache 2.0) | INT8 ConvRot W8A8 (18.9 GB) + 4-step / 8-step LoRAs | `text-to-image` (up to 4K), `image-editing`, `multi-reference-editing`, `4-step-turbo-lora`, `8-step-fast-lora`, `vae-free-mot` (pure Rust Candle, zero Python) |
| `sensenova-u1.6-fp8-e4m3fn.safetensors` / `sensenova-u1.6-bf16.safetensors` | SenseNova-U1.6 8B MoT FP8 / Full BF16 | FP8 E4M3FN (18.9 GB) / BF16 (35.1 GB) | `text-to-image` (up to 4K), `image-editing`, `multi-reference-editing` |
| `sensenova-u1.5-8b-mot-tailsteer.safetensors` | SenseNova-U1.5 8B MoT TailSteer | BF16 sharded | `multi-turn-editing` (20-turn consistency), `multi-reference-editing` |
| `sdxl-base-1.0.safetensors` | Stable Diffusion XL 1.0 | FP16 | `text-to-image`, `keyframe-generation` |

---

## 2. Transports, Endpoints & Authentication

### Transports

| Mode | Endpoint / Command | Notes |
| :--- | :--- | :--- |
| **Local `rti-runner mcp` (Recommended)** | `rti-runner mcp` (stdio) | Zero Node.js, zero `mcp-remote`, zero WebSockets, zero cloud relay. Uses `https://mcp.rti.ai` **only** for Firebase auth and runner directory REST (`capabilities.lan_url`), or bypasses cloud completely with `RTI_RUNNER_URLS=http://<ip>:8787` + optional `RTI_LAN_SECRET`. All RPCs, auto-uploaded local references, and rendered asset downloads (`rti_get_asset`) travel directly over LAN/VPN HTTP (`:8787`). |
| **Self-Hosted HTTP JSON-RPC** | `POST /mcp` (Discovery: `GET /mcp`) | Default port `8081` (or `3000` in Docker Compose). Use the host's LAN IP (e.g., `http://192.168.x.x:8081/mcp`) when mobile or remote clients need to stream generated MP4s. |
| **SSE** | `GET /mcp/sse` + `POST /mcp/messages` | For harnesses using HTTP+SSE transport. |
| **Self-Hosted STDIO** | `node server/dist/mcp-stdio.js` (`pnpm --dir server mcp:stdio`) | Uses local `RTI_SQLITE_PATH` and resolves asset URLs against `RTI_SERVER_URL` (default `http://localhost:8081`). |

### Auth Headers

- `Authorization: Bearer <token>` — Standard user/account bearer token. (In
  local dev with `RTI_ALLOW_TEST_AUTH=true`, `Bearer test-token:<uid>` is
  accepted.)
- `x-rti-tenant-id: <tenant_id>` — Optional explicit tenant scope header.

### Supporting HTTP Endpoints

- `GET /healthz` — Server health probe.
- `GET /assets/<asset_id>` — Range-capable MP4/WAV/PNG media endpoint (supports
  `GET`, `HEAD`, prefix and suffix `Range: bytes=...` probes, and Private
  Network Access CORS).
- `POST /takes/<take_id>/last-frame` — Extracts or returns the final frame image
  for seamless take continuation.

---

## 3. MCP Resources

Read state directly via `resources/list` and `resources/read`:

- `rti://runners` — Registered GPU runners, online/offline status, VRAM/GPU
  capabilities, and verified `.safetensors` inventory (`application/json`).
- `rti://takes` — Flat media library of all generated and in-progress takes,
  prompts, and output asset links (`application/json`).
- `rti://takes/<take_id>` — Single take record by ID (`application/json`).
- `rti://catalog` — `.safetensors`-only policy and full `SAFETENSORS_MODEL_CATALOG`
  (`application/json`).

---

## 4. MCP Tools

### Discovery & Inspection

- **`rti_list_runners`** — List registered GPU runners, status, VRAM, and `.safetensors` inventory.
  - Input: `{ tenant_id?: string }`
- **`rti_get_model_catalog`** — Return supported `.safetensors` checkpoints and quantization presets.
  - Input: `{}`
- **`rti_list_takes`** — List generated and in-progress takes.
  - Input: `{ status?: "pending" | "generating" | "completed" | "failed" | "cancelled" }`
- **`rti_get_job_status`** — Inspect live pipeline stage, step/chunk counters, ETA, and `asset_id`.
  - Input: `{ id: string }` *(required: `job_id` or `take_id`)*
- **`rti_get_asset`** — Get playback URL (`url`) and local path for a completed take or asset filename.
  - Input: `{ id: string }` *(required: `take_id` or asset filename e.g. `take_xxx.mp4`)*

### Generation & Job Control

- **`rti_generate_take`** — Enqueue a video, audio, or keyframe take on an online runner (enforces `.safetensors` policy) and return `{ take_id, job_id, ... }`.
  - Required: `prompt` (`string` — structured per the [MiniMax-H3 Video Prompt Writing Guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) with optional `I2VA`/`FL2VA`/`L2VA` alignment instruction line followed by `integrated_multimodal_description: [Shot 1] ...`, `overall_soundscape: ...`, and **`non_diegetic_music: N/A`** by default so H3 never generates colliding background music; use `(S1)`/`(S2)` speaker IDs and `<d>[English] ...</d>` dialogue tags; see [../rti-director/SKILL.md](../rti-director/SKILL.md))
  - Optional:
    - `label`: Shot title (e.g., `"Shot 1 - Opening Pitch"`)
    - `action`: Generation action (default `"Generate"`)
    - `runner_id`: Specific target runner ID (when omitted, the control plane automatically routes to an online runner whose installed `.safetensors` models and `available_loras` satisfy the job, spreading work across multi-GPU clusters)
    - `model_id`: `.safetensors` checkpoint ID (auto-selects `"minimax-h3-ref2va-turbo-4step-int8.safetensors"` when `reference_audio_path` or `reference_image_paths` is supplied, otherwise `"minimax-h3-pi-4step-dwd-int8.safetensors"`)
    - `profile_id`: Continuity Profile ID (`rti_upsert_profile`) enforcing `forbidden_terms`, `audio_policy: "diegetic_only"` (`non_diegetic_music: N/A`), and optional `default_seed`
    - `aspect_ratio`: `"16:9"` (default) | `"9:16"` | `"1:1"` | `"2.39:1"`
    - `width`, `height`: Explicit 32px-aligned pixel dimensions (`256`–`2048`, e.g. `1280`×`704` or `1344`×`768` for HD; overrides `aspect_ratio` default `704×480`)
    - `camera_movement`: `"static"` (default) | `"pan_right"` | `"pan_left"` | `"zoom_in"` | `"tracking"`
    - `seed`: Optional deterministic seed
    - `reference_image_paths`: `string[]` (up to 9 character/style/scene reference images `<Picture 1>`..`<Picture 9>`; automatically selects Ref2VA)
    - `reference_audio_path`: `string` (optional `<Audio 1>` reference voice/style/soundtrack audio <= 15s, or timbre reference for ACE-Step)
    - `reference_audio_paths`: `string[]` (optional list of up to 3 reference voice WAVs `<Audio 1>`..`<Audio 3>`, each true `32 kHz` stereo `<= 15s`; requires Ref2VA)
    - `loras`: `Array<{ name: string, strength?: number, start_step?: number, end_step?: number }>` (optional stackable/step-gated `.safetensors` LoRA adapters resolved in `minimax-h3/loras/`; returns `LORA_NOT_INSTALLED` if missing)
    - `video_shift`: `number` (optional video flow-shift override `1.0`–`20.0`; default `12.0` for Ref2V/Base, `6.0` for FL2VA 768p Turbo)
    - `audio_shift`: `number` (optional audio flow-shift override `1.0`–`10.0`; default `3.0`)
    - `sampler`: `"auto"` | `"euler"` | `"res_multistep"` (optional sampler override; `auto` picks `euler` for Turbo/DWD, `res_multistep` otherwise)
    - `reference_audio_tail_path`: `string` (optional trailing ~0.25s WAV tail from `rti_extract_continuation`)
    - `first_frame_path`: `string` (initial frame image/video path for I2VA / shot continuation)
    - `last_frame_path`: `string` (optional final frame image/video path for FL2VA / pi-H3 DWD conditioning)
    - `context_noise_sigma`: `number` (`0.0`–`0.25`, MovieRoll P5 context noise on clean history while pinning AdaLN at `0.999`; use `0.02`–`0.05` on chained clips)
    - `latent_tail_path`: `string` (dual-head `.safetensors` latent tail asset ID from previous take for zero-roundtrip continuation)
    - `latent_tail_frames`: `integer` (`5` = 2 latents / `0.21s` default, or `22` = 7 latents / `0.92s`, modulo-5 aligned)
    - `emit_latent_tail`: `boolean` (emit dual-head `.safetensors` tail alongside MP4; default `true` for `pi-H3` DWD)
    - `sink_frame_path`: `string` (immutable Shot-0 sink anchor image or `.safetensors` checkpoint for MovieRoll Sink+Recent identity lock)
    - `mid_anchor_paths`: `string[]` (optional event-middle anchor frames attended by shallow blocks only under MovieRoll HieraKV)
    - `hierakv_shallow_blocks`: `integer` (`1`–`49`, default `6` when `mid_anchor_paths` is set — drops mid-anchors after block `k`)
    - `window_prompts`: `string[]` (ordered per-window event prompts for uninterrupted `>15s` MultiDiffusion single-takes)
    - `window_overlap_sec`: `number` (MultiDiffusion raised-cosine overlap in seconds, default `2.33s`, snapped to modulo-5 grid)
    - `duration_sec`: `number` (`5.0`–`15.0` native MiniMax H3; `16.0`–`60.0` continuous MultiDiffusion on `pi-H3`; `10.0`–`600.0` on ACE-Step 1.5)
    - `steps`: `integer` (optional denoising steps, default `4` for `minimax-h3-pi-4step-dwd-int8.safetensors`, `2` for `minimax-h3-pi-2step-dwd-int8.safetensors`, `20` for stock MiniMax H3)
    - `enable_video`: `boolean` (default `true`; set `false` for audio-only speech/music takes)
    - `enable_speech`: `boolean` (set `true` for Ming 3.0 TTS speech synthesis)
    - `speech_prompt`: `string` (spoken text for Ming 3.0 TTS; supports inline paralinguistic tags `[Breathing]`, `[Laughter]`, `[Sigh]`, `[Cough]`, `[Uhm]`, `[Surprise-ah]`, `[Surprise-oh]`, `[Dissatisfaction-hnn]`, `[Confirmation-en]`, `[Question-ei/ah/en/oh/huh]`; use normal casing with punctuation/pauses rather than ALL-CAPS for clean emphasis)
    - `speech_speed`: `"slow"` | `"medium"` | `"fast"` (native Ming 3.0 `"语速"` preset; works alongside `reference_audio_path` zero-shot cloning)
    - `speed`: `number` (`0.25`–`4.0`, optional fine-grained pitch-preserving tempo multiplier, e.g. `0.85` for extra-slow delivery)
    - `speech_pitch`: `"low"` | `"medium"` | `"high"` (native Ming 3.0 `"基频"` preset)
    - `speech_volume`: `"low"` | `"medium"` | `"high"` (native Ming 3.0 `"音量"` preset)
    - `emotion`: `string` (e.g. `"happy"`, `"sad"`, `"angry"`, `"surprised"`, `"fearful"`, `"disgusted"`, `"calm"`, `"neutral"`, or custom label)
    - `speech_style`: `string` (optional Ming 3.0 `"风格"` delivery style; works alongside zero-shot voice cloning)
    - `voice_id`: `"US_Emma"` | `"US_James"` | `"UK_George"` | `"UK_Charlotte"` | `"US_Stella"` (built-in Ming 3.0 voice when not cloning via `reference_audio_path`)
    - `reference_text`: `string` (optional transcript of `reference_audio_path` for acoustic prompt-latent continuation in Ming 3.0 cloning)
    - `voice_description`: `string` (free-form Director Mode description without `reference_audio_path`/`voice_id`, or folded into `"风格"` when cloning)
- **`rti_generate_music`** — **Default tool for ALL music, cinematic scores, soundtracks, and songs.** **Always prefer pure-Rust Candle ACE Music V1 Flash (`ace-music-v1-flash.safetensors`) FIRST whenever installed on an online runner** (dramatically richer wall-of-sound production density than ACE-Step 1.5); fall back to **ACE-Step 1.5 Turbo** (`ace-step-1.5-turbo.safetensors`) only when `ace-music-v1-flash` is unavailable. Produces a cohesive 48 kHz stereo WAV (`5s`–`600s`).
  - Required: `prompt` (`string` — rich musical caption describing instrumentation, texture, dynamics, tempo/groove feel, genre, and emotional arc)
  - Optional:
    - `label`: Track title (e.g., `"Main Trailer Score"`)
    - `model_id`: `"ace-music-v1-flash.safetensors"` (default — always try first if installed) | `"ace-step-1.5-turbo.safetensors"` (fallback)
    - `lyrics`: `string` (omit or pass `"[Instrumental]"` for pure instrumentals/film scores with zero vocals; provide structured `[Verse]`/`[Chorus]` lyrics for vocal tracks)
    - `duration_sec`: `number` (`5.0` to `600.0`, default `60.0`)
    - `bpm`: `integer` (`30`–`300`)
    - `keyscale`: `string` (e.g., `"Eb minor"`, `"D minor"`, `"C major"`, `"F# minor"`)
    - `timesignature`: `string` (`"2"`, `"3"`, `"4"`, `"6"`)
    - `vocal_language`: `string` (defaults to `"unknown"` for instrumental, `"en"` for vocal lyrics)
    - `shift`: `number` (`1.0`, `2.0`, or `3.0`; default `3.0`)
    - `infer_method`: `"ode"` (default) | `"sde"`
    - `seed`: `integer` (deterministic seed)
    - `reference_audio_path`: `string` (optional reference WAV for timbre conditioning on ACE-Step 1.5)
    - `runner_id`: `string` (specific runner ID with `ace-music-v1-flash` or `ace-step-1.5` installed)
- **`rti_generate_image`** — **Default local image generator (up to 4K).** Runs pure-Rust Candle **SenseNova-U1.6-8B-MoT** (`NEO-unify` VAE-free Mixture-of-Transformers, Apache 2.0, zero Python, strictly `.safetensors`-only) with optional 4-step or 8-step distilled `.safetensors` LoRAs.
  - Required: `prompt` (`string` — English or Chinese description; wrap desired rendered text in quotes)
  - Optional:
    - `model_id`: `.safetensors` variant (default `"sensenova-u1.6-int8-convrot.safetensors"`; options: `"sensenova-u1.6-fp8-e4m3fn.safetensors"`, `"sensenova-u1.6-bf16.safetensors"`)
    - `fast_lora`: `"4step"` (`4` steps, CFG `1.0`) | `"8step"` (`8` steps, CFG `1.0`) | `"none"` (`50` steps, CFG `4.0`)
    - `lora_strength`: `number` (`0.0`–`2.0`, default `1.0`)
    - `aspect_ratio`: `"1:1"`, `"16:9"`, `"9:16"`, `"3:2"`, `"4:3"`, `"21:9"`, `"2.39:1"`, etc.
    - `width`, `height`: explicit 32px-aligned pixel dimensions (`256`–`4096`), or `pixel_budget` (default `1048576` = `1024×1024`, up to `16777216` = `4096×4096`)
    - `steps`, `cfg_scale`, `cfg_norm` (`"none"` | `"global"` | `"channel"` | `"cfg_zero_star"`), `timestep_shift` (default `3.0`), `seed`, `label`, `runner_id`
- **`rti_edit_image`** — **Pure-Rust Candle SenseNova-U1.6-8B-MoT single & multi-reference image editor** (relighting, object replacement, wardrobe/style edits, subject transfer across `Image-1`, `Image-2`, ...).
  - Required: `prompt` (`string` — editing instruction referencing `Image-1`, `Image-2`, ... when passing multiple images) **plus** at least one of `source_take_id`, `source_asset_id`, or `reference_image_paths` (`string[]`)
  - Optional: `model_id` (default `"sensenova-u1.6-int8-convrot.safetensors"`; also supports `"sensenova-u1.5-8b-mot-tailsteer.safetensors"` for long multi-turn chains), `fast_lora` (`"4step"` | `"8step"` | `"none"`), `lora_strength`, `aspect_ratio`, `width`, `height`, `pixel_budget`, `steps`, `cfg_scale`, `img_cfg_scale` (default `1.0`; `> 1.0` enables dual image+text CFG), `cfg_norm`, `timestep_shift`, `seed`, `label`, `runner_id`
- **`rti_upscale_take`** — **Pure-Rust Candle Video & Image Super-Resolution** (strictly `.safetensors`-only, zero Python). Preserves original audio tracks on video takes. Pick by visual domain:
  - **2D anime / cel-shaded animation (preferred default):** `span-modern-spanimation-2x.safetensors` (`2x_ModernSpanimationV1.safetensors`, pure-Rust SPAN — ~1.3s/frame on DGX Spark, ~100× faster than SeedVR2, crisp anime eyes & clean cel fills with zero speckles). Users can also try supported alternative `.safetensors` anime models auto-detected by the same engine: `animesharp-v4-fast.safetensors` (`2x-AnimeSharpV4_Fast_RCAN_PU.safetensors`), `animesharp-v4-rcan` (`2x-AnimeSharpV4_RCAN.safetensors`, ~5–19s/frame, gentler on blurry distant source smudges), `2x_AniSD_AC_G6i2b_SPAN_190K.safetensors`, or `4x_SPANkendata.safetensors`.
  - **Photorealistic, live-action & 3D CGI:** **SeedVR2** 1-step diffusion (`Comfy-Org/SeedVR2`) with Wavelet/AdaIN color fix and ComfyUI-exact **causal temporal VAE slicing** (`split_size = 4` pixel frames / `1` latent frame, keeping VAE VRAM constant regardless of `batch_size`), custom CUDA NTHWC Winograd `F(2×2, 3×3)` + GroupNorm + 3D Pixel-Shuffle kernels, full temporal window attention (`wt = t.min(8)`), and raised-cosine temporal chunk blending.
  - Required: `source_take_id` (existing completed take ID) **or** `source_asset_id` (direct `.mp4`/`.png`/`.jpg` asset filename)
  - Optional:
    - `model_id`: `.safetensors` variant (default `"seedvr2-3b-int8-convrot.safetensors"` for photoreal/3D CGI; use `"span-modern-spanimation-2x.safetensors"` as preferred 2D anime upscaler, or optional alternatives `animesharp-v4-fast.safetensors`, `animesharp-v4-rcan`, `2x_AniSD_AC_G6i2b_SPAN_190K.safetensors`, `4x_SPANkendata.safetensors`; also supports `seedvr2-3b-fp8-e4m3fn.safetensors`, `seedvr2-3b-fp16.safetensors`, `seedvr2-7b-int8-convrot.safetensors`, `seedvr2-7b-sharp-int8-convrot.safetensors`, `seedvr2-7b-fp16.safetensors`)
    - `upscale_factor`: `number` (`1.0`–`4.0`, default `2.0`)
    - `target_resolution`: `integer` (optional short-side target in pixels, e.g., `1080`, `1440`, or `2160` for 4K)
    - `aspect_ratio`: `string` (optional target aspect ratio, e.g. `"16:9"` to center-crop & conform to exact `3840×2160` 4K or `1920×1080` 1080p)
    - `batch_size`: `integer` (`1`–`97`, `4k+1` aligned; server default `5`, **always pass `49` on video for steady faces/pans** — small `batch_size <= 13` causes frame-to-frame skin shimmer/waviness)
    - `temporal_overlap`: `integer` (`0`–`32`; default `4`, **pass `9` with `batch_size: 49`** or `5` with `batch_size: 21` to align on exact 4-frame latent strides)
    - `tile_size`: `integer` (`256`–`2048`, default `768`; **pass `1024`** for 1080p/4K with `batch_size: 49` — avoid combining `tile_size: 2048` with `batch_size >= 49` at `1080p`+ to prevent DiT/cache OOM)
    - `tile_overlap`: `integer` (feathered overlap between adjacent spatial tiles in pixels, default `64`)
    - `color_fix`: `"wavelet"` (default) | `"adain"` | `"none"`
    - `steps`: `integer` (default `1` for SeedVR2 1-step distillation)
    - `seed`, `label`, `runner_id`
  - **Recommended presets by runner GPU:**
    - **DGX Spark (128 GB unified) / RTX 5090 (32 GB) — Video 1080p or 4K:** `{ target_resolution: 1080 | 2160, aspect_ratio: "16:9", batch_size: 49, temporal_overlap: 9, tile_size: 1024, color_fix: "wavelet" }`
    - **Consumer 16 GB GPU (RTX 4080 / 5070 Ti / 5080) — Video:** `{ batch_size: 21 | 33, temporal_overlap: 5 | 9, tile_size: 768 | 1024, color_fix: "wavelet" }`
    - **Still Images:** `{ batch_size: 1, temporal_overlap: 0, tile_size: 1024, color_fix: "wavelet" }`
- **`rti_face_fix`** — **Pure-Rust `.safetensors`-only H3 Face Fix (V2V Track-Crop-Refine-Composite)**. Solves `16×16` DiT token starvation on distant/wide-shot character faces (`< 120px` tall) by cropping & scaling a tracked box (`start_box` → `end_box`) up to `512×512`, running partial-noise MiniMax-H3 Ref2VA V2V (`denoise_strength: 0.45`, `steps: 8`) anchored to `reference_image_path` (`<Picture 1>`), and cosine-feather compositing back onto the original video with untouched audio. Run before SPAN/SeedVR2 upscaling whenever QA reveals small-face distortion; pass `enabled: false` to bypass.
- **`rti_upsert_profile` / `rti_get_profile` / `rti_list_profiles`** — Create and inspect Continuity Profiles (character/set bible, `forbidden_terms`, `audio_policy: "diegetic_only"` enforcing `non_diegetic_music: N/A`, canonical reference images, default seed).
- **`rti_extract_continuation`** — Extract exact final PNG frame and trailing 0.25s stereo WAV tail from a completed take for seamless shot-to-shot chaining.
- **`rti_prepare_webrtc_upload`** — Stage reference PNGs, keyframes, or voice-cloning WAVs directly onto a GPU runner over LAN/VPN HTTP (`PUT http://<runner>:8787/assets/<id>`, optional `?normalize_audio_32k=true`, up to 2 GiB, authenticated via `RTI_LAN_SECRET` or direct Firebase ID token verification). Tool name is kept for compatibility; local file paths passed to `rti_generate_take` are also auto-uploaded directly. **Zero media bytes ever touch Cloudflare.**
  - Required: `asset_id` (`string`, filename-only e.g. `"ref_hero.png"` or `"hisoka_ref.wav"`)
  - Optional: `file_path` (`string` — local path uploaded directly by `rti-runner mcp`), `runner_id` (`string`), `normalize_audio_32k` (`boolean` — runner automatically normalizes uploaded audio to true `32 kHz` stereo `<= 15s` PCM WAV `<stem>_32k.wav` inside its enclave)
- **`rti_inspect_take`** — Closed-loop visual & audio QA on any completed take/asset: extracts a contact sheet PNG grid (default `4×3` = 12 frames), MP3 audio preview, exact `ffprobe` duration/dimensions, and `tblend` `motion_yavg` score. Runs locally on `server/` or as a runner-side job (`job_type: "inspect_take"`) on Cloud MCP so zero media bytes traverse the control plane.
  - Optional: `take_id` (`string`), `asset_id` (`string`), `grid_cols` (`2`–`8`, default `4`), `grid_rows` (`2`–`6`, default `3`), `extract_audio` (`boolean`, default `true`), `compute_motion` (`boolean`, default `true`), `runner_id` (`string`)
- **`rti_cancel_job`** — Cancel a queued or running job or take.
  - Input: `{ id: string }` *(required: `job_id` or `take_id`)*

### Sequence Editing & Timelines

- **`rti_generate_timeline`** — Build an ordered interactive timeline (probed durations, cached thumbnails, cumulative timecodes, stitch-ready `stitch_args`, and inline HTML timeline widget) from an ordered list of `take_ids` (supports completed + in-progress takes, sequential playback, 1-click scene continuation, and optional FFmpeg stitching via `rti_stitch_takes`).
  - Required: `take_ids`: `string[]` — Ordered array of take IDs or asset filenames
  - Optional: `title` (`string`), `transition` (`"cut"` | `"crossfade"`), `crossfade_duration_sec` (`number`)
- **`rti_stitch_takes`** — Stitch completed takes into a single master MP4 via FFmpeg with cinema transitions, EBU R128 loudness normalization, and sidechain-ducked ACE-Step 1.5 master score mixing.
  - Optional (provide `take_ids` or `clips`):
    - `take_ids`: `string[]` — Ordered array of take IDs or asset filenames
    - `clips`: Array of `{ take_id?: string, asset_id?: string, trim_start?: number, trim_end?: number, transition?: "cut" | "dissolve" | "wipeleft" | "wiperight" | "smoothleft" | "smoothright" | "slideleft" | "slideright" | "circleopen" | "circleclose" | "fadeblack", transition_duration_sec?: number, dedup_first_frame?: boolean, mute_audio?: boolean }` (pass `mute_audio: true` on vacuum space, title card, or silent visual clips so H3 ambient rumble never competes with or ducks the ACE-Step 1.5 soundtrack)
    - `label`: Master take title (default `"Stitched Master Cut"`)
    - `transition`: Default per-cut transition (default `"cut"`; always prefer `"cut"` + `dedup_first_frame: true` paired with generated transitory bridge clips over manual wipes/`fadeblack`; reserve `"dissolve"` strictly for non-dark time-passage montages)
    - `crossfade_duration_sec`: `number` (overlap duration for non-cut transitions)
    - `normalize_audio`: `boolean` (per-clip EBU R128 `loudnorm` so diegetic dialogue/SFX levels match cleanly across shots)
    - `audio_micro_fade_sec`: `number` (de-click micro-fade at hard-cut seams, default `0.035`)
    - `score_audio_asset_id`: `string` (take ID or WAV asset filename from `rti_generate_music` / ACE-Step 1.5)
    - `score_volume_db`: `number` (gain in dB for the score bed, default `-10`)
    - `ducking`: `boolean` (sidechain-duck score bed under diegetic dialogue/SFX, default `true`)
    - `score_mute_ranges`: Array of `{ start_sec: number, end_sec: number }` for dramatic smash-cuts to complete silence
    - `subtitles`: Array of `{ start_sec: number, end_sec: number, text: string, speaker?: string, style?: "default" | "emphasis" | "whisper" }` — timed post-production captions burned into the master MP4 via styled ASS subtitles (always use this instead of AI-rendered text for dialogue captions)
    - `subtitle_font_size`: `integer` (`16`–`96`, auto-scaled to video height when omitted)
    - `runner_id`: Optional target runner ID when running FFmpeg stitching on a GPU runner via Cloud MCP (`worker/` automatically dispatches `job_type: "stitch_takes"` to an online runner with zero server bandwidth!)
    - `upscale_4k_16_9`: `boolean` — When `true`, automatically queues a pure-Rust Candle SeedVR2 `16:9` 4K (`3840×2160`) tiled restoration job on the stitched master video and returns `upscale_take` & `upscale_job`
    - `upscale_with_seedvr2` / `upscale_model_id` / `upscale_target_resolution` / `upscale_aspect_ratio` / `upscale_tile_size` / `upscale_color_fix` / `upscale_runner_id`: Fine-grained post-stitch SeedVR2 upscaling options

### Inline Chat Generative UI

- **`rti_render_widget`** — Return self-contained HTML5 UI for inline embedding in chat (Antigravity `<agent-embed>`, ChatGPT Interactive Widgets, or Claude HTML Artifacts).
  - Required: `widget`: `"take-config"` | `"take-player"` | `"sequence-stitcher"` | `"timeline"`
  - Optional: `take_id` (`string` for `take-player`), `take_ids` (`string[]` for `timeline` or `sequence-stitcher`), `title` (`string` for `timeline`), `default_prompt` (`string` for `take-config`), `first_frame_path` (`string` for `take-config`)

---

## 5. Standard Chat-First Execution Workflow

1. **Preflight**: Call `rti_list_runners` (or read `rti://runners`) to verify at
   least one runner is `online` and has the needed `.safetensors` files (`minimax-h3`
   for video, `ace-step-1.5` for music). If no runner is online, tell the user to
   start their runner (`rti-runner cli` / desktop app) and sign in.
2. **Create Continuity Profile (Multi-Take Projects)**: Call `rti_upsert_profile`
   with `audio_policy: "diegetic_only"` (which automatically enforces
   `non_diegetic_music: N/A`), canonical `character_bible`, `set_bible`,
   `forbidden_terms`, and `default_seed`.
3. **Craft & Enqueue Video Takes (No H3 Background Music)**: Structure MiniMax-H3
   prompts with **`non_diegetic_music: N/A`** by default (and
   `overall_soundscape: N/A` for pure silent space/title shots; see
   [../rti-director/SKILL.md](../rti-director/SKILL.md)). Call `rti_generate_take`
   with `profile_id`, `aspect_ratio`, `camera_movement`, `duration_sec`, and any
   references.
4. **Generate Cohesive Music Score with ACE-Step 1.5**: Call **`rti_generate_music`**
   (`ace-step-1.5-turbo.safetensors`) with a rich musical caption, `duration_sec`
   matching the full sequence length (`10s`–`600s`), `bpm`, `keyscale`,
   `timesignature`, and `lyrics: "[Instrumental]"` (or lyrics for vocal songs).
5. **Monitor**: Poll `rti_get_job_status` with the returned `job_id` or
   `take_id` until `status` is `completed` (or `failed`/`cancelled`).
6. **Stitch with Crisp Hard Cuts & Score Mix**: Audit every clip seam for
   physical continuity (inserting transitory bridge clips where needed), then
   call `rti_stitch_takes` with `clips` using seamless theatrical hard cuts
   (`transition: "cut"`, `dedup_first_frame: true` on chained I2VA takes; avoid
   masking missing beats with `smoothleft`/`wipeleft`/`fadeblack`), plus
   `score_audio_asset_id` (the ACE Music / ACE-Step WAV), `normalize_audio: true`,
   `ducking: true`, and optional `score_mute_ranges` for dramatic silence drops.
7. **Always Present via UI Widget in Chat**: For **every** completed take from
   `rti_generate_take` or `rti_stitch_takes`, **always** call
   `rti_render_widget` (`widget: "take-player"`, `take_id`) and display the
   resulting UI widget to the user in chat (alongside `rti_get_asset` if a
   direct download URL is needed). Never respond with only plain-text links.
   - Use pure inline CSS with `var(--token, fallback)` so embeds render across
     light/dark/sandboxed hosts without external CDNs.
   - Stream video via direct LAN/VPN HTTP (`GET http://<runner>:8787/assets/<id>`) or download locally via `rti_get_asset` rather
     than base64-inlining large MP4s.

---

## 6. Verification & Troubleshooting

- **Runner check**: Verify `GET http://<runner-ip>:8787/healthz` returns `200 OK` with `mode: "lan-direct"` (and unauthenticated `POST /rpc` returns `401`).
- **Auth-directory check (optional cloud mode)**: Verify `GET https://mcp.rti.ai/healthz` returns `200 OK` with `mode: "auth-directory-only"` and `websockets: false`.
- **Local MCP check**: Confirm `rti-runner mcp` (stdio) exposes all `18` tools and `rti_list_runners` lists expected runners as `online`.
- **No runner online**: Ensure each runner is started with `--headless` (or desktop mode), reachable on port `8787`, and configured with matching `RTI_RUNNER_URLS` + `RTI_LAN_SECRET` (or logged in to the same Firebase account).
- **`.safetensors` error**: Check `model_id` ends in `.safetensors` and matches
  an entry in `rti_get_model_catalog`.
- **Unreachable runner across Docker/LAN/VPN**: Set `RTI_RUNNER_ADVERTISE_URL=http://<lan-ip>:8787` (or use `--network host`) on the runner so advertised URLs use the reachable LAN/VPN IP instead of a bridge address or `127.0.0.1`.
