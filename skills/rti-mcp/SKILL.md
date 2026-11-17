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

---

## 1. Supported Capabilities & `.safetensors` Model Catalog

Query live capabilities via `rti_get_model_catalog` or resource `rti://catalog`.

| `model_id` | Family | Quantization | Capabilities |
| :--- | :--- | :--- | :--- |
| `minimax-h3-fl2va-int8.safetensors` *(default)* | MiniMax H3 Video+Audio (T2VA / FL2VA) | INT8 ConvRot bundle | `text-to-video-audio` (24 fps video + 32 kHz stereo audio), `first-last-frame-conditioning`, `native-speech-audio` |
| `minimax-h3-ref2va-int8.safetensors` | MiniMax H3 Ref2VA Multi-Reference | INT8 ConvRot bundle | `reference-to-video-audio` (`<Picture 1..9>`, `<Audio 1>`), `reference-voice-lipsync`, `native-speech-audio` |
| `minimax-h3-fastvideo-8step.safetensors` | FastVideo FastH3 8-Step Distilled | INT8 Distilled | `fast-text-to-video-audio`, `rapid-prototyping` |
| `wan-2.1-t2v-14b-fp8.safetensors` | Wan 2.1 14B Cinema | FP8 Scaled | `high-resolution-video`, `complex-motion` |
| `ming-3.0-tts-0.5b.safetensors` | Ming 3.0 TTS Voice Synth | FP16 | `zero-shot-voice-cloning`, `44.1khz-speech-synthesis` |
| `sdxl-base-1.0.safetensors` | Stable Diffusion XL 1.0 | FP16 | `text-to-image`, `keyframe-generation` |

---

## 2. Transports, Endpoints & Authentication

### Transports

| Mode | Endpoint / Command | Notes |
| :--- | :--- | :--- |
| **HTTP JSON-RPC** | `POST /mcp` (Discovery: `GET /mcp`) | Default port `8081` (or `3000` in Docker Compose). Use the host's LAN IP (e.g., `http://192.168.x.x:8081/mcp`) when mobile or remote clients need to stream generated MP4s. |
| **SSE** | `GET /mcp/sse` + `POST /mcp/messages` | For harnesses using HTTP+SSE transport. |
| **STDIO** | `node server/dist/mcp-stdio.js` (`pnpm --dir server mcp:stdio`) | Uses local `RTI_SQLITE_PATH` and resolves asset URLs against `RTI_SERVER_URL` (default `http://localhost:8081`). |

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
  - Required: `prompt` (`string` — structured per the [MiniMax-H3 Video Prompt Writing Guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) with optional `I2VA`/`FL2VA`/`L2VA` alignment instruction line followed by `integrated_multimodal_description: [Shot 1] ...`, `overall_soundscape: ...`, and `non_diegetic_music: ...`, using `(S1)`/`(S2)` speaker IDs and `<d>[English] ...</d>` dialogue tags; see [../rti-director/SKILL.md](../rti-director/SKILL.md))
  - Optional:
    - `label`: Shot title (e.g., `"Shot 1 - Opening Pitch"`)
    - `action`: Generation action (default `"Generate"`)
    - `runner_id`: Specific target runner ID
    - `model_id`: `.safetensors` checkpoint ID (default `"minimax-h3-fl2va-int8.safetensors"`)
    - `aspect_ratio`: `"16:9"` (default) | `"9:16"` | `"1:1"` | `"2.39:1"`
    - `camera_movement`: `"static"` (default) | `"pan_right"` | `"pan_left"` | `"zoom_in"` | `"tracking"`
    - `reference_image_paths`: `string[]` (up to 9 character/style/scene reference images `<Picture 1>`..`<Picture 9>`; automatically selects Ref2VA)
    - `reference_audio_path`: `string` (optional `<Audio 1>` reference voice/style/soundtrack audio <= 15s)
    - `first_frame_path`: `string` (initial frame image/video path for I2VA / shot continuation)
    - `duration_sec`: `number` (configurable target duration in seconds, `5.0` to `15.0` on MiniMax H3's `17k + 5` frame grid at `24 fps`)
    - `steps`: `integer` (optional denoising steps, default `20`)
- **`rti_cancel_job`** — Cancel a queued or running job or take.
  - Input: `{ id: string }` *(required: `job_id` or `take_id`)*

### Sequence Editing

- **`rti_stitch_takes`** — Concatenate or crossfade multiple completed takes/assets into a single master MP4 via FFmpeg and register a new master take.
  - Optional (provide `take_ids` or `clips`):
    - `take_ids`: `string[]` — Ordered array of take IDs or asset filenames
    - `clips`: Array of `{ take_id?: string, asset_id?: string, trim_start?: number, trim_end?: number }`
    - `label`: Master take title (default `"Stitched Master Cut"`)
    - `transition`: `"cut"` (default) | `"crossfade"`
    - `crossfade_duration_sec`: `number` (used when `transition` is `"crossfade"`)

### Inline Chat Generative UI

- **`rti_render_widget`** — Return self-contained HTML5 UI for inline embedding in chat (Antigravity `<agent-embed>`, ChatGPT Interactive Widgets, or Claude HTML Artifacts).
  - Required: `widget`: `"take-config"` | `"take-player"` | `"sequence-stitcher"`
  - Optional: `take_id` (`string` for `take-player`), `take_ids` (`string[]` for `sequence-stitcher`), `default_prompt` (`string` for `take-config`), `first_frame_path` (`string` for `take-config`)

---

## 5. Standard Chat-First Execution Workflow

1. **Preflight**: Call `rti_list_runners` (or read `rti://runners`) to verify at
   least one runner is `online` and has the needed `.safetensors` files. If no
   runner is online, tell the user to start their runner (`rti-runner cli` /
   desktop app) and sign in.
2. **Craft & Enqueue**: Structure multi-beat prompts with explicit timing/beats
   (`Act 1 -> Act 2 -> Act 3`; see [../rti-director/SKILL.md](../rti-director/SKILL.md)
   for MiniMax H3 visual & audio prompting patterns). Call `rti_generate_take`
   with `aspect_ratio`, `camera_movement`, `duration_sec`, and any references.
3. **Monitor**: Poll `rti_get_job_status` with the returned `job_id` or
   `take_id` until `status` is `completed` (or `failed`/`cancelled`).
4. **Always Present via UI Widget in Chat**: For **every** completed take from
   `rti_generate_take` or `rti_stitch_takes`, **always** call
   `rti_render_widget` (`widget: "take-player"`, `take_id`) and display the
   resulting UI widget to the user in chat (alongside `rti_get_asset` if a
   direct download URL is needed). Never respond with only plain-text links.
   - Use pure inline CSS with `var(--token, fallback)` so embeds render across
     light/dark/sandboxed hosts without external CDNs.
   - Note: For remote/mobile chat clients, `<video>` inside tightly sandboxed
     iframes may need self-contained `data:video/mp4;base64,...` faststart
     previews alongside the direct HD MP4 download link.
5. **Extend or Stitch via Chat**:
   - **Extend**: Pass the prior take's last frame (`first_frame_path`, plus the
     same `reference_image_paths` / `reference_audio_path`) into a new
     `rti_generate_take` call.
   - **Stitch**: Call `rti_stitch_takes` with the ordered `take_ids` or `clips`
     (with optional trims and `"crossfade"` transition), then present the master
     take with `rti_get_asset` and `rti_render_widget`.

---

## 6. Verification & Troubleshooting

- **Server check**: Verify `GET /healthz` returns `200 OK` and `GET /mcp` lists
  all 9 tools and 3 resources.
- **No runner online**: Ensure the runner is running with the same server URL
  and logged in to the same account/tenant.
- **`.safetensors` error**: Check `model_id` ends in `.safetensors` and matches
  an entry in `rti_get_model_catalog`.
- **Video stalls on mobile**: Confirm the server was started with `HOST=0.0.0.0`
  and accessed over a reachable LAN/public URL rather than `127.0.0.1`.
