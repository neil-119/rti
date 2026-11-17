---
name: rti-director
description: Agent-first video/audio generation and sequence stitching director using the RTI MCP Server, local GPU desktop runner (.safetensors only), and interactive Generative UI widgets.
---

# RTI Director Skill (`rti-director`)

Use this skill whenever the user wants to generate anime/video/audio shots, inspect local GPU runner status, preview generated takes, or combine multiple takes into a stitched master MP4 using RTI.

## 1. Architecture & Core Principles

1. **Agent-First Control Plane (`server/`)**:
   - No rigid studio hierarchy (`Projects -> Seasons -> Episodes -> Scenes` has been retired). Users organize takes conversationally in their own chat projects/threads.
   - Persistence is backed by SQLite (`/data/rti.sqlite` in Docker) with flat `runners`, `takes`, `jobs`, and `runner_messages` tables.
   - Multi-take assembly is handled conversationally in chat via the **`rti_stitch_takes`** MCP tool (`POST /takes/stitch`) and inline sequence stitcher widgets (`rti_render_widget` / chat embeds).
2. **Strict `.safetensors` Model Policy**:
   - **ONLY `.safetensors` model weights are permitted** across all model discovery, quantization catalogs, runner registrations, and take generation jobs.
   - Never specify or allow `.ckpt`, `.pt`, `.bin`, `.pth`, or `.pickle` files.

---

## 2. Available MCP Tools & Resources (`http://localhost:8081/mcp`, `/mcp/sse`, or STDIO)

### MCP Resources
- `rti://runners`: Active GPU runners, VRAM stats, and verified model inventory.
- `rti://takes`: Flat media library of all generated takes.
- `rti://catalog`: Supported `.safetensors` model weights and quantization profiles.

### MCP Tools
| Tool Name | Purpose |
| :--- | :--- |
| `rti_list_runners` | List online local GPU runners, VRAM capabilities, and verified `.safetensors` model inventory. |
| `rti_get_model_catalog` | Retrieve available `.safetensors` checkpoints (`minimax-h3-fl2va-int8.safetensors`, `sdxl-base-1.0.safetensors`). |
| `rti_generate_take` | Queue a video/audio or keyframe take on the local GPU runner. Accepts `prompt`, `aspect_ratio`, `camera_movement`, `seed`, `reference_image_paths`, `reference_audio_path`, `reference_audio_tail_path`, `first_frame_path`, `duration_sec`, and optional `enable_scene_cuts`. Returns `take` and `job`. |
| `rti_extract_continuation` | Extract exact final frame PNG (`frame_asset_id`) and trailing 0.25s audio WAV (`audio_tail_asset_id`) from a completed take for seamless shot-to-shot chaining. |
| `rti_get_job_status` | Poll live progress (`progress`, `stage`, `step`/`total_steps`, `chunk`/`total_chunks`, `eta_seconds`) and output `asset_url`. |
| `rti_list_takes` | List generated and in-progress takes in the flat media library. |
| `rti_get_asset` | Resolve the HTTP streaming URL (`/assets/:asset_id`) and local file path for any take or asset. |
| `rti_stitch_takes` | Concatenate or crossfade an ordered list of `take_ids` or `clips` (`transition: "cut"` default for seamless chained takes) into a single master MP4 via FFmpeg. |
| `rti_cancel_job` | Cancel a queued or running take/job. |
| `rti_render_widget` | Render self-contained HTML5 Generative UI widgets (`take-config`, `take-player`, `sequence-stitcher`). |

---

## 3. Official MiniMax-H3 Prompt Writing Guide (`T2VA` / `I2VA` / `FL2VA` / `L2VA`) & Multi-Take Continuity

Always follow the official [MiniMax-H3 Video Prompt Writing Guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) when constructing prompts for `rti_generate_take`:

### A. Task Overview & Part 1 Alignment Instruction
- **T2VA** (Text-to-Video-Audio): No image-alignment prefix; begins directly with the three core fields.
- **I2VA** (First-frame reference via `first_frame_path` or `reference_image_paths`): First line must be:
  ```text
  For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.
  ```
   Structure: **first-frame anchor -> action onset -> continuous development -> result or reaction**.
- **FL2VA** (First-and-last-frame reference): First line must be:
  ```text
  How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.
  ```
  Structure: **first-frame state -> observable intermediate changes -> progressively narrowing differences -> last-frame state**.
- **L2VA** (Last-frame reference): First line must be:
  ```text
  How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the S.SS-second mark of the target video.
  ```
  *(Where `N` is the final shot index and `S.SS` is the duration to two decimal places, followed by one blank line before the three core fields.)*

### B. Part 2: The Three Required Core Fields
Every MiniMax-H3 prompt body uses three structured fields separated by blank lines:
```text
integrated_multimodal_description: [Shot 1] 2D-animated, ...

overall_soundscape: ...

non_diegetic_music: ...
```
1. **`integrated_multimodal_description`**:
   - Describes visuals, actions, shots, speakers, dialogue, singing, and synchronized diegetic audio along the timeline.
   - Start `[Shot 1]` with the visual style (`Cinematic`, `live-action`, `2D-animated`, `3D CG`, `claymation`, `watercolor`, `vintage film`) and initial framing/composition (e.g., `medium close-up`, `medium-wide shot`).
   - **Shots & Cuts**: Do not add a timestamp to `[Shot 1]`. For subsequent shots, use sequential shot numbers and strictly increasing cut timestamps within the video duration:
     ```text
     [Shot 2] At 00:02.000, the camera cuts to...
     ```
     Use `the camera cuts to`, `the shot cuts to`, `the shot transitions to`, `the shot changes to`, or `the shot switches to`.
   - **Single-Side Character Staging Per Shot**: Because each `2x2` DiT patch covers `32x32` pixels, frame characters in **medium close-up with sharp facial detail** and only include the characters physically present in that camera angle. When cutting from Character A on the left side of an arena (`[Shot 1]`) to Character B on the opposing right side (`[Shot 2]`), do **not** place Character A into `[Shot 2]`'s prompt or reference image.
2. **Camera Motion (`Motion Type + Amplitude + Speed`)**:
   - Write camera motion as a natural English action sentence inside the shot rather than stacked tags at the end:
     - **Motion types**: `Zoom In / Zoom Out`, `Push In / Pull Out`, `Pan Left / Pan Right`, `Truck Left / Truck Right`, `Tilt Up / Tilt Down`, `Pedestal Up / Pedestal Down`, `Arc Shot`, `Tracking Shot`, `Static Shot`, `Shake Slightly / Shake Strongly`, `POV`, `Roll Clockwise / Roll Counterclockwise`.
     - **Amplitude** (optional): `with small amplitude`, `with large amplitude`.
     - **Speed** (optional): `at slow speed`, `at fast speed`.
     - Example: `The camera pushes in with small amplitude at slow speed as the trainer raises the Pokéball.`
3. **Speakers, Dialogue, and Singing (`(S1)`, `(S2)` + `<d>[Language] ...</d>`)**:
   - Assign stable speaker IDs `(S1)`, `(S2)` to vocalizing characters. Keep the same ID across shots; non-speaking characters get no ID.
   - Place the speaker's description (age, gender, pitch, timbre, speaking rate, accent) and delivery action **outside** `<d>`, and place **only** the language tag and verbatim dialogue **inside** `<d>`:
     ```text
     The older man with a bold, resonant, raspy voice (S1) says: <d>[English] I choose you! Go!</d>
     ```
   - For off-screen voiceover, use `says in an off-screen voiceover: <d>[English] ...</d> while his lips remain completely closed.`
   - Use `<scenetrans>` at both ends when dialogue crosses a cut (`continues seamlessly across the cut`), and `<cutoff>` when truncated by the end of the video.
   - Place any visible on-screen text (signs, banners, labels) in double quotation marks `"..."` verbatim.
4. **`overall_soundscape`**:
   - Write 1–4 English sentences in one continuous paragraph summarizing ambient sound, physical action sounds, and non-verbal human sounds across the full video (e.g., electric sparks crackling, flames roaring, footsteps, stadium crowd ambience). Do **not** repeat dialogue here. Use `N/A` only when complete silence is requested.
5. **`non_diegetic_music`**:
   - Write 1–3 English sentences describing background score instrumentation, tempo, rhythm, and dynamics (avoid abstract mood words), or use `N/A` when there is no background music.

### C. Full-Reference Mode (`Ref2VA` via `reference_image_paths` / `reference_audio_path`)
When passing one or more reference images (`<Picture 1>..`) and/or a reference audio clip (`<Audio 1>`, <= 15s), follow the official [MiniMax-H3 Full-Reference Prompt Writing Guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md). The runner automatically selects the stock `minimax_h3_ref2va_pruned_int8_convrot.safetensors` checkpoint and encodes `<Picture i>: <vision>` and `<Audio 1>: ` directly into Qwen3-VL + DiT `PackedLayout` with zero prompt rewriting and zero manual audio/video post-processing:

Six required sections in exact order:
1. **`subject_definitions:`** — Define `<Subject N>`, `<Picture N>`, `<Audio N>`:
   - Visual character/scene/object from `<Picture i>` -> `<Subject 1> is ... in <Picture 1>, ...`
   - Frame anchor -> `<Picture N> is the first frame of [Shot 1], ...`
   - Audio timbre/signal reference -> `<Audio 1> is the voice-timbre reference for <Subject 1> (S1), containing ...` (or reused soundtrack)
2. **`summary:`** — Start with square-bracketed task-type prefix (`[reference generation]`, `[reference generation + audio reference]`, `[keyframe completion + audio reuse]`, etc.) followed by one concise English paragraph using the defined labels.
3. **`retention_analysis:`** — One line per defined label with fixed English markers:
   - Visual (`<Subject N>`, `<Picture N>`): `fully_preserved`, `partially_preserved`, `attribute_transfer`, `weak_reference`
   - Audio (`<Audio N>`): `fully_copy`, `partially_copy`, `reference`, `weak_reference`
4. **`detailed_description:`** — Establish style in 1–2 sentences before `[Shot 1]`, cite `<Subject N> (Sx)` / `<Picture N>` / `<Audio N>` naturally at first appearance and along dialogue/action events (`<d>[English] ...</d>`), with strictly increasing `[Shot 2] At MM:SS.mmm, ...` cut timestamps matching the `5.0s–15.0s` take duration.
5. **`overall_soundscape:`** — Ambient and physical sound effects (and any sound-effect reference to `<Audio N>`).
6. **`non_diegetic_music:`** — Instrumentation, tempo, and dynamics (or `N/A`).

### D. Duration Grid & Native Single-Pass Pipeline
1. **Configurable `5.0s–15.0s` Durations**: MiniMax H3 natively generates single-pass continuous multi-shot audio+video takes at `24 fps` aligned to its `17k + 5` frame grid (`124` frames = `5.17s`, `192` frames = `8.00s`, `243` frames = `10.13s`, `362` frames = `15.08s`) with synchronized `40 Hz` -> `32 kHz` stereo BigVGAN audio.
2. **Multi-Take Chaining (`rti_extract_continuation` -> `rti_stitch_takes`)**:
   - Only for longer sequences (> 15s), call **`rti_extract_continuation`** on Take `N` to obtain `frame_asset_id` and `audio_tail_asset_id`, then pass them to Take `N + 1` (`first_frame_path`, `reference_audio_tail_path`), and stitch takes with **`rti_stitch_takes`**.
3. **Positive Visual Directives Only**:
   - Phrase framing positively (e.g., `"medium close-up foreground focus on Subject 1, clean stadium background"` rather than negative constraints).

---

## 4. Chat-First Interactive Workflow (No Custom Web Pages)

All configuration, extensions, variations, playback, and sequence stitching happen directly inside the user's chat interface via MCP tools (`rti_generate_take`, `rti_extract_continuation`, `rti_stitch_takes`, `rti_render_widget`) and inline chat embeds. Never direct the user to open external `/widgets/*` browser tabs or custom web UI pages.

---

## 5. Multi-Platform Inline Widget Rendering (Antigravity, ChatGPT, Claude)

### A. Antigravity Generative UI (`<agent-embed>`)
1. **Self-Contained Artifact**: Write HTML artifact to `<appDataDir>\brain\<conversation-id>/<name>.html` with `write_file` and `ArtifactMetadata`.
2. **Inline Chat Embed**: Render directly in the chat stream:
   ```html
   <agent-embed src="file:///<artifact_dir>/<name>.html"></agent-embed>
   ```
3. **Styling & Media Reliability**:
   - Inline `<style>` CSS with `var(--card, ...)`, `var(--foreground, ...)`, `var(--border, ...)`, `var(--primary, ...)` (do not rely solely on external CDN scripts, and do not declare fallback overrides on `:root`).
   - Transparent root background: `body { background: transparent; }`.
   - Compact height strictly under 500px (no `h-screen`, `min-h-screen`, or `100vh`).
   - Always stream arbitrary-size videos via **WebRTC DataChannel** (`ws://<host>:8081` signaling with STUN-only ICE `stun:stun.l.google.com:19302` and Range-request HTTP fallback `GET /assets/<id>`) plus direct download link (`GET /assets/<id>?download=1`). Never inline Base64 video data URIs.

### B. ChatGPT Interactive Widgets & Claude HTML Artifacts
- **Container**: Self-contained single-file HTML/CSS/JS bundle with `var(--token, fallback)` defaults so widgets render cleanly across standalone sandboxes.
- **In-Chat Follow-ups**: Extending a take, creating variations, and stitching sequences are triggered directly through chat prompts and MCP tool calls.

