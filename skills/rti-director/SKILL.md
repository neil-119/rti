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

## 2. Available MCP Tools & Resources (`rti-runner mcp` STDIO, or self-hosted `http://localhost:8081/mcp`)

### MCP Resources
- `rti://runners`: Active GPU runners, VRAM stats, and verified model inventory.
- `rti://takes`: Flat media library of all generated takes.
- `rti://catalog`: Supported `.safetensors` model weights and quantization profiles.

### MCP Tools
| Tool Name | Purpose |
| :--- | :--- |
| `rti_list_runners` | List online local GPU runners, VRAM capabilities, and verified `.safetensors` model inventory. |
| `rti_get_model_catalog` | Retrieve available `.safetensors` checkpoints (`minimax-h3-ref2va-turbo-4step-int8.safetensors`, `minimax-h3-ref2va-turbo-8step-int8.safetensors`, `minimax-h3-pi-4step-dwd-int8.safetensors`, `minimax-h3-pi-2step-dwd-int8.safetensors`, `minimax-h3-fl2va-int8.safetensors`, `sensenova-u1.6-int8-convrot.safetensors`, `seedvr2-3b-int8-convrot.safetensors`, `seedvr2-7b-int8-convrot.safetensors`, `ace-music-v1-flash.safetensors`, `ace-step-1.5-turbo.safetensors`, `ming-3.0-tts-0.5b.safetensors`). |
| `rti_upsert_profile` | Create/update a Continuity Profile (character/set bible, `forbidden_terms`, `audio_policy: "diegetic_only"` enforcing `non_diegetic_music: N/A`, default seed). |
| `rti_generate_image` | **Default local keyframe & concept-art generator (up to 4K).** Pure-Rust Candle **SenseNova-U1.6-8B-MoT** (`sensenova-u1.6-int8-convrot.safetensors`, Apache 2.0, zero Python, `.safetensors`-only) with `fast_lora` (`"4step"` / `"8step"` / `"none"`), `aspect_ratio`, `pixel_budget` (up to `4096×4096`), `steps`, `cfg_scale`, `seed`. |
| `rti_edit_image` | **Pure-Rust Candle SenseNova-U1.6-8B-MoT single & multi-reference image editor.** Edit keyframes (`source_take_id` / `source_asset_id`) or composite multiple references (`reference_image_paths` as `Image-1`, `Image-2`, ...) for locked character/wardrobe/set consistency before video generation. |
| `rti_generate_take` | Queue a video/audio or keyframe take on a local GPU runner (auto-routed by installed `.safetensors` model & `available_loras`). Accepts `prompt`, `profile_id`, `aspect_ratio`, explicit 32px-aligned `width`/`height` (e.g. `1280`×`704` or `1344`×`768` for HD), `camera_movement`, `seed`, `reference_image_paths`, `reference_audio_path`, `reference_audio_paths`, `loras`, `video_shift`, `audio_shift`, `sampler`, `reference_audio_tail_path`, `first_frame_path`, `last_frame_path`, `duration_sec` (`5–15s` native, `16–60s` continuous MultiDiffusion on `pi-H3`), and MovieRoll × `pi-H3` long-horizon controls (`context_noise_sigma`, `latent_tail_path`, `latent_tail_frames`, `emit_latent_tail`, `sink_frame_path`, `mid_anchor_paths`, `hierakv_shallow_blocks`, `window_prompts`, `window_overlap_sec`). Returns `take` and `job`. |
| `rti_prepare_webrtc_upload` | **Direct LAN/VPN HTTP asset staging.** Uploads reference PNGs and voice-cloning WAVs directly to a GPU runner (`PUT /assets/<id>` on `:8787`, up to 2 GiB). Supports `normalize_audio_32k: true` so the runner automatically normalizes uploaded voice refs to true `32 kHz` stereo `<= 15s` PCM WAV inside its enclave. Local paths on `rti_generate_take` are also auto-uploaded directly. **Zero media bytes ever touch Cloudflare.** |
| `rti_inspect_take` | **Closed-loop visual & audio QA.** Extracts a `4×3` (12-frame) contact sheet PNG, an MP3 audio preview, exact `ffprobe` duration/dimensions, and `tblend` `motion_yavg` motion score. Supports windowed frame-by-frame auditing via **`start_sec`, `end_sec`, and `burn_timestamps: true`** (`drawtext` PTS overlay) to pinpoint 3–6 frame impact glitches or chained pop-ins directly on the GPU runner. |
| `rti_generate_music` | **Default music engine.** Generate a 48 kHz stereo soundtrack, film score, or vocal song (`5s`–`600s`) using pure-Rust Candle **ACE Music V1 Flash** (`ace-music-v1-flash.safetensors`, default) or **ACE-Step 1.5 Turbo** (`ace-step-1.5-turbo.safetensors`). Accepts `prompt`, `lyrics`, `duration_sec`, `bpm`, `keyscale`, `timesignature`, `vocal_language`, `shift`, `seed`, `reference_audio_path`. |
| `rti_upscale_take` | **Pure-Rust Candle Video & Image Upscaling (strictly `.safetensors`-only, zero Python).** Pick by visual style: **(1) 2D anime / cel-shaded animation & illustration → `span-modern-spanimation-2x.safetensors` (`2x_ModernSpanimationV1.safetensors`, preferred default, ~1.3s/frame on DGX Spark, ~100× faster than SeedVR2, clean flat anime eyes & razor-sharp ink lines, zero photoreal hallucination or white speckles)** — users can also try supported alternative `.safetensors` anime models (`animesharp-v4-rcan` / `2x-AnimeSharpV4_RCAN.safetensors` and `animesharp-v4-fast` / `2x-AnimeSharpV4_Fast_RCAN_PU.safetensors` from `Kim2091/2x-AnimeSharpV4`, plus `2x_AniSD_AC_G6i2b_SPAN_190K.safetensors` and `4x_SPANkendata.safetensors`) if desired; **(2) photorealistic, live-action & 3D CGI → `seedvr2-3b-int8-convrot.safetensors`** (`batch_size: 49`, `temporal_overlap: 9`, `tile_size: 1024`, `color_fix: "wavelet"` on 32 GB+ / DGX Spark; `batch_size: 21–33` on 16 GB GPUs). Preserves original audio tracks. |
| `rti_face_fix` | **Pure-Rust `.safetensors`-only H3 Face Fix (V2V Track-Crop-Refine-Composite).** Fixes small/distant character faces (`< 120px` tall) that suffer from `16×16` DiT token starvation on wide shots: tracks `[start_box -> end_box]`, scales up to `512×512`, runs low-denoise MiniMax-H3 Ref2VA V2V (`denoise_strength: 0.45`, `steps: 8`) anchored to `<Picture 1>` bust ref, and blends back with a cosine-feathered ellipse (preserving background & audio). Proactively run before upscaling whenever `rti_inspect_take` spots tiny-face distortion (toggleable on/off via `enabled`). |
| `rti_extract_continuation` | Extract exact final frame PNG (`frame_asset_id`), trailing 0.25s audio WAV (`audio_tail_asset_id`), and any emitted dual-head `.safetensors` latent tail (`latent_tail_asset_id`) from a completed take for seamless shot-to-shot chaining. |
| `rti_get_job_status` | Poll live progress (`progress`, `stage`, `step`/`total_steps`, `chunk`/`total_chunks`, `eta_seconds`) and output `asset_url`. |
| `rti_list_takes` | List generated and in-progress takes in the flat media library. |
| `rti_get_asset` | Resolve the HTTP streaming URL (`/assets/:asset_id`) and local file path for any take or asset. |
| `rti_generate_timeline` | Build an ordered interactive timeline (probed durations, thumbnails, cumulative timecodes, stitch args, and timeline HTML widget). |
| `rti_stitch_takes` | Stitch ordered `clips` (including silent dark **`type: "title_card"`** bumpers with `duration_sec`, `title`, `body`, `bg_color` — zero `loudnorm`) with crisp theatrical hard cuts (`cut` + `dedup_first_frame`, or duplicate-clip `trim_start`/`trim_end` flash splicing), per-clip `fade_in_sec`/`fade_out_sec`, EBU R128 loudness normalization, sidechain-ducked ACE Music / ACE-Step score mixing (`score_audio_asset_id`, `score_start_sec`, `score_trim_start_sec`, `score_mute_ranges`), strict broadcast CFR 24 fps H.264 High L4.1, and **burned-in post-production `subtitles`** (`.ass` cues). |
| `rti_cancel_job` | Cancel a queued or running take/job. |
| `rti_render_widget` | Render self-contained HTML5 Generative UI widgets (`take-config`, `take-player`, `sequence-stitcher`, `timeline`). |

---

## 2A. Pre-Production Asset Intake & Missing-Materials Checklist (Ask the User Upfront!)

Before generating shots for a new multi-shot scene or anime/film short, audit what the user has already provided and **proactively prompt them for any missing materials** so the very first render nails likeness, voices, art style, and pacing:

1. **Character Visual References (`reference_image_paths` / `<Picture 1..9>`):**
   - Ask for **clean screenshots or bust portraits** of each character (head-to-shoulders/chest with signature outfit, weapon, or markings) — or confirm if they want you to source/generate canonical reference plates via `rti_generate_image` / `rti_edit_image` and crop them to **equal head/eye/shoulder scale** before animating.
   - If the scene features iconic groups/armies/props, ask for a clean text-free reference plate of them too.
2. **Reference Voice Clips (`reference_audio_paths` / `<Audio 1>`):**
   - If the user wants **native voice cloning & lip-sync** (MiniMax-H3 Ref2VA), ask for a **clean 5–15s SFX-free audio clip** (and preferred timestamp range if from a longer clip) for **each speaking character** — matching the emotional register they want (e.g., calm/breathy vs. intense). Stage directly to your GPU runner over LAN/VPN HTTP (`rti_prepare_webrtc_upload` with `normalize_audio_32k: true`, or pass local file paths directly to `rti_generate_take`).
3. **Art Style & Environment Anchor:**
   - Ask which anime/film art style to lock (e.g., *Solo Leveling*, *Apothecary Diaries*, cinematic live-action) and for any reference screenshot of the setting/arena (marked `partially_preserved` so the camera moves freely).
4. **Music Reference Track / Vibe (`rti_generate_music`):**
   - Ask if they want an original soundtrack (default **ACE Music V1 Flash**) and whether they have a reference track/timestamp range (which you can trim and listen to via `read_file` to match BPM, half-time feel, key, and vocal vs. instrumental texture).
5. **Transition, Continuity & Final Delivery Specs:**
   - Confirm target resolution (`1280×704` HD vs. **SeedVR2 `3840×2160` 4K 16:9**), language + post-production burned-in subtitles (`rti_stitch_takes.subtitles`), and whether to include an intro bumper or a **2.5s Fan-Made AI Content Disclaimer** (`clips: [{ type: "title_card", duration_sec: 2.5, title: "FAN-MADE AI CONTENT DISCLAIMER", body: "...", bg_color: "#08080D" }]`).
   - Plan **last-frame chaining (`rti_extract_continuation` → `first_frame_path`)** for every continuous physical seam, pure Ref2VA for hard cuts / geometry changes, and explicit transitory bridge beats instead of manual wipes.

---

## 2B. Choosing the Right Model (Ask & Guide the User First)

Before queueing video generation, guide the user clearly based on whether they need **voice cloning / multi-reference consistency** or **maximum speed**:

| User Need | Recommended `model_id` | Why Pick This Model |
| :--- | :--- | :--- |
| **Video WITH native voice cloning (`<Audio 1>`) or multi-image refs (`<Picture 1..9>`)** | **`minimax-h3-ref2va-turbo-4step-int8.safetensors`** (fast) or **`minimax-h3-ref2va-turbo-8step-int8.safetensors`** (higher fidelity) | Uses `lightx2v/Minimax-h3-Turbo` Ref2VA LoRA (768p Euler flow-matching, CFG=1.0, `shift_v=12.0`/`shift_a=3.0`; note `shift_v=6.0` applies only to FL2VA 768p) + full Video & Audio VAEs for native lip-synced voice cloning and longer-horizon character/world consistency. |
| **Fastest video WITHOUT voice cloning (T2VA / I2VA / FL2VA / 16–60s MovieRoll)** | **`minimax-h3-pi-4step-dwd-int8.safetensors`** (default) or **`minimax-h3-pi-2step-dwd-int8.safetensors`** (draft) | `pi-H3 1.5` Direct Wavelet Decoding skips the 36-layer Video VAE for ultra-fast generation and supports MovieRoll continuous MultiDiffusion (`16–60s`) + dual-head latent-tail chaining. **Do NOT pass `reference_audio_path` or `reference_image_paths`.** |
| **Still images & multi-ref keyframe editing (up to 4K)** | **`sensenova-u1.6-int8-convrot.safetensors`** | Use `rti_generate_image` / `rti_edit_image` to lock character/style keyframes before animating. |
| **Music / film scores / songs (48 kHz stereo)** | **`ace-music-v1-flash.safetensors`** (default) or `ace-step-1.5-turbo.safetensors` | Generate one cohesive soundtrack (`5s–600s`) via `rti_generate_music` and mix under `rti_stitch_takes`. |
| **Standalone TTS / zero-shot voice cloning** | **`ming-3.0-tts-0.5b`** | Audio-only 44.1 kHz narration/dialogue (`enable_video: false, enable_speech: true`). |
| **4K restoration / upscaling (2D anime & cel-shaded)** | **`span-modern-spanimation-2x.safetensors`** (`2x_ModernSpanimationV1.safetensors`, **preferred**) | Pure-Rust Candle **SPAN** (`AshtakaOOf/safetensored-upscalers`, 15 MB). **Preferred default for 2D anime:** ~1.3s/frame on DGX Spark (~100× faster than SeedVR2) with crisp clean anime eyes, flat cel fills, and zero photoreal iris hallucination or white ink-edge speckles. Users can also try alternative supported `.safetensors` models (auto-detected by the pure-Rust SPAN + RCAN/RCAN-PU engine) if desired: `animesharp-v4-rcan` (`2x-AnimeSharpV4_RCAN.safetensors`) / `animesharp-v4-fast` (`2x-AnimeSharpV4_Fast_RCAN_PU.safetensors`, slower at ~5–19s/frame and gentler on blurry distant source smudges), `2x_AniSD_AC_G6i2b_SPAN_190K.safetensors`, or `4x_SPANkendata.safetensors`. |
| **4K restoration / upscaling (photorealistic / 3D CGI)** | **`seedvr2-3b-int8-convrot.safetensors`** | 1-step diffusion temporal restoration via `rti_upscale_take` — best when you *want* natural photographic skin/metal/cloud micro-texture (avoid on 2D anime eyes!). |

*Auto-routing note:* When `model_id` is omitted on `rti_generate_take`, RTI automatically selects `minimax-h3-ref2va-turbo-4step-int8.safetensors` if `reference_audio_path` or `reference_image_paths` is supplied, and `minimax-h3-pi-4step-dwd-int8.safetensors` otherwise.

---

## 3. Official MiniMax-H3 Prompt Writing Guide (`pi-H3 1.5` & `LightX2V Ref2VA Turbo`) & Multi-Take Continuity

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
   - Write 1–4 concise English sentences summarizing strictly **physical diegetic** ambient sound, action foley, and non-verbal human sounds (e.g., footsteps, metallic knock, lab ventilation). Do **not** repeat dialogue or mention music here.
   - **Use `overall_soundscape: N/A`** whenever a shot should be completely silent (e.g., deep space exteriors, title cards, montage visuals meant to ride purely over an ACE-Step 1.5 soundtrack) so MiniMax-H3 generates zero stray hums or unwanted audio!
5. **`non_diegetic_music` (ALWAYS `N/A` BY DEFAULT!)**:
   - **DEFAULT RULE**: Always write literally **`non_diegetic_music: N/A`** on MiniMax-H3 video prompts! Never write prose sentences like `"None. Complete absence of background music or score..."` — those words leak musical concepts into H3's text encoder and trigger unwanted background music.
   - Only describe music inside H3's `non_diegetic_music` field if the user explicitly asks for H3-generated music on a single standalone clip. For **all** trailers, short films, multi-take sequences, and any request needing music, disable H3 music via `non_diegetic_music: N/A` (and attach a Continuity Profile with `audio_policy: "diegetic_only"`) and generate the unified soundtrack with **ACE-Step 1.5** (`rti_generate_music`)!

### C. Full-Reference Mode (`LightX2V Ref2VA Turbo` via `reference_image_paths` / `reference_audio_path`)
When passing one or more reference images (`<Picture 1>..`) and/or a reference audio clip (`<Audio 1>`, <= 15s), use **`minimax-h3-ref2va-turbo-4step-int8.safetensors`** (fast) or **`minimax-h3-ref2va-turbo-8step-int8.safetensors`** (higher fidelity, v1.1) — auto-selected if `model_id` is omitted — following the official [MiniMax-H3 Full-Reference Prompt Writing Guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md). The runner loads `minimax_h3_ref2va_pruned_int8_convrot.safetensors` + the LightX2V Turbo LoRA (`208` merged/attached layers, Euler CFG=1.0, `shift_v=12.0`/`shift_a=3.0` for Ref2V 768p; `shift_v=6.0`/`shift_a=3.0` applies only to FL2VA 768p) and encodes `<Picture i>: <vision>` and `<Audio 1>: ` directly into Qwen3-VL + DiT `PackedLayout`:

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
5. **`overall_soundscape:`** — Strictly physical diegetic ambient/foley sound effects (or `N/A` for silent shots).
6. **`non_diegetic_music:`** — **`N/A`** by default (generate all music separately with ACE Music V1 Flash via `rti_generate_music`).

#### C2. Ref2VA Cinematography, Character-Lock & Directing Rules (Empirically Verified)
Controlled A/B tests and multi-version full-sequence runs on `MiniMax-H3 Ref2VA` (`1280×704` Base 20-step `res_multistep` vs. `LightX2V Turbo 8-Step`) prove that **stiff front-facing "paper-doll" shots, mismatched character heights, torso-sized small props, character-design drift across cuts, and abrupt continuity jumps are solved primarily by reference hygiene, shot grammar, and transitory bridge beats — not brute-forcing more diffusion steps or masking seams with FFmpeg wipes.** Always follow these eleven rules whenever generating action, dialogue, or multi-character scenes on `Ref2VA`:
1. **Always use the strict 6-section Ref2VA schema** (`subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:`, `overall_soundscape:`, `non_diegetic_music: N/A`) whenever passing `reference_image_paths` or `reference_audio_path`. Never fall back to the 3-field `integrated_multimodal_description:` format on Ref2VA.
2. **Use tight bust / upper-body portraits — never stiff full-body A-pose character sheets:** Full-body standing cutouts on plain studio backgrounds cause `CFG=1.0` Turbo to copy-paste characters facing straight at the camera — and the video can even hard-cut directly onto the reference sheet's plain studio background! Crop character refs tightly (head-to-chest/shoulders + signature weapon/emblem) and mark environment plates `partially_preserved` in `retention_analysis:` so the camera stays free to move in 3D space.
3. **Equal-head-scale ref crops & explicit stature parity:** Ref2VA maps reference pixel proportions *and* adjectives directly into world scale. Crop every character bust ref so **head/eye/shoulder heights occupy matching pixel proportions** inside their squares, and state relative stature symmetrically (e.g., `"two tall lean fighters of identical height and stature"` — never call only one character `"tall"`). On face-to-face standoffs, specify `"exact same eye level and equal height"`.
4. **32×32 px tiny-prop resolution rule, scale anchors & explicit 3D Z-order (even at 720p+):**
   - Because the `16×` Video VAE + `2×2` DiT patch grid yields **`32×32` px tokens**, rendering at **`1280×704` or `1344×768`** shrinks each patch from `5.9%` down to `4.2–4.5%` of frame height (sharper faces & hands), **but** paper-thin projectiles (playing cards, coins, needles) still inflate into poster-sized objects if prompted as readable props in wide/medium shots or wedged tightly between two close-up faces!
   - **Rule:** Describe flying small projectiles as **razor-thin glowing energy streaks / darts** in flight. When showing an actual playing card / coin / dagger clash, **frame slightly wider chest-up** and explicitly anchor real-world scale (`"small compact real-life poker-sized playing card, smaller than his fingers and palm, held low at chest height cleanly between their torsos with both faces unobstructed"`).
   - **Explicit 3D foreground-to-background Z-order on overlapping weapon/prop blocks:** Always specify which object is closer to the camera (e.g., `"the curved steel dagger sits clearly in the close foreground crossing IN FRONT OF the glowing pink card, while his fingers hold the upright card directly behind the blade shielding his throat"`), or the model may invert depth ordering and draw the blocking prop in front of the attacking blade.
5. **Tight-cut sakuga grammar, physically airtight tether/pull choreography & directional parity (zero Naruto runs, zero push-rods, zero unearned recoil):**
   - **Flash-step vanish over running cycles:** Never hold multi-second wide side-profile full-body running cycles (limbs turn stiff / "Naruto run"). Replace sprints with a **`0.35s` coiled kick-off → instant flash-step vanish → rapid scorched/cracked-stone wake**, and use authentic impact editing: **angled OTS setup → pink-dart ground impact & boot launch → crisp steel-spark blade parries → point-blank lunge & clash → equal-eye-level deadlock**.
   - **Zero unearned recoil & physically airtight tether / pull-into-wall choreography:** Never show a character sliding backward without an immediate visible cause, and **NEVER prompt a tether/gum pulling a target toward a wall while the tether extends AWAY from that wall** (which looks like a rigid stick pushing them!) and **NEVER prompt spinning loops/270° hammer-throws around the caster** (which collapse into a floating hula-hoop detached from the target!). To smash a tethered target into a wall via a pure pull, use **pure pull-past-sidestep physics**:
     1. Caster yanks ONE single straight taut strand **toward themselves** (e.g., left → right).
     2. Target (with the strand visibly glued to their chest) rockets **along the exact pull vector toward the caster** in **`0.35–0.50s`**, caster **smoothly sidesteps**, and target's momentum carries them straight past the caster into the stone wall behind the caster!
     3. Target climbs out of the wall rubble with the tether now stretching taut back toward the caster in the arena center, followed by a whip-pan along the strand to the caster's close-up!
   - **Physical blade contact (no premature glowing slash beams):** For close-quarters melee fighters, describe crisp steel-on-steel / metallic spark impacts strictly at the point of blade contact — avoid prompting `"slash wave"` or `"energy beam"` for melee swings (which can appear before the arm moves or look like off-canon projectile beams).
   - **Clean momentum exits (no empty air-slashes):** If a lunge transitions into a counter-attack in the next shot, end on clean forward momentum rather than scripting weapon swings at empty air with no visible target.
   - **Hidden-summon reveal discipline & stationary crowd discipline:** Never show a summoned ally/creature standing idle in `[Shot 1]` before the summon command is spoken — start on a tight close-up of the summoner (`[Shot 1]`) and reveal the summon/army erupting on `[Shot 2]`/`[Shot 3]` *after* the spoken command. During dialogue standoffs with an army/crowd in the background, explicitly state `"standing completely still, rigid, and motionless in silent formation"` so background soldiers don't jog aimlessly in place.
6. **Break every 10–15s take into 4–5 rapid timed multi-shot cuts** (`[Shot 1]`, `[Shot 2] At 00:02.400, the camera cuts to ...`, every ~1.6–3.5s) with deliberate camera angle diversity (**low-angle over-the-shoulder**, **extreme low-angle insert**, **tight upper-torso tracking**, **Dutch-angle upward tilt**, **equal-eye-level close-up**), pairing every cut with `Motion Type + Amplitude + Speed` action verbs. Single `[Shot 1]` prompts collapse 15s fights into flat stage theater.
7. **Default to Last-Frame Continuation (`rti_extract_continuation` -> `first_frame_path`) on Continuous Scenes — And Know When NOT to Chain:**
   - **Why independent parallel renders break continuity:** When Shot `N+1` continues the same physical clash, weapon contact, crater aftermath, doorway, or crowd/army layout from Shot `N`, rendering Shot `N+1` from scratch invites MiniMax-H3 to hallucinate different weapon shapes, drop held props (e.g., blocking cards), shift character proportions, or teleport background armies.
   - **Default rule for continuous seams (MiniMax-H3 -> MiniMax-H3):** Whenever Shot `N+1` picks up the same moment, space, or physical state as Shot `N`, **always chain from Shot `N`'s last frame** via `rti_extract_continuation` -> `first_frame_path` (plus optional `reference_audio_tail_path` for continuous SFX/room tone) **together with** your canonical `reference_image_paths` bust/set plates, and pass `dedup_first_frame: true` in `rti_stitch_takes`! Because the extracted frame already came from MiniMax-H3 itself, there is **zero art-style jump**, and weapon/prop/spatial continuity stays 100% locked.
   - **Exact `<Picture N>` indexing when passing BOTH `first_frame_path` and `reference_image_paths` to Ref2VA:** The runner automatically prepends `first_frame_path` as **`<Picture 1>`** (define `<Picture 1> is the first frame of [Shot 1], continuing directly from the previous take...` and mark `<Picture 1>: fully_preserved`), while `reference_image_paths[0..]` shift to **`<Picture 2>`, `<Picture 3>`, ...** so character faces and outfits remain locked as the camera moves away from Frame 0.
   - **Clean-frame QA gate & edge pop-in check:** Inspect the trailing frames of Shot `N` first — never feed a blurry, mid-flash, or distorted smear frame as `first_frame_path`. After rendering chained Shot `N+1`, also inspect its opening `0.0–0.6s` densely (`fps=5`) for character edge pop-ins before a pan starts (if a body pops in at `+0.2s`, trim the head cleanly at `+0.5s` during stitching!).
   - **When to OMIT `first_frame_path` (critical!):**
     - **Spatial state mismatches:** Never chain from an earlier shot whose floor/set geometry contradicts the new shot (e.g., chaining an army-encircling-crater shot from an earlier flat-floor shot where commanders stood in the center caused the army to charge its own commanders with no crater!). When the geometry/centerpiece changed (like a newly formed crater with a character inside it), render pure Ref2VA (`first_frame_path: None`) directly describing the new spatial anchor!
     - **Intentional hard cuts** to a completely different camera setup, reverse angle, reaction close-up, or new location/time where inheriting Frame 0 would force an unnatural morph instead of a crisp cut — render those in **pure Ref2VA** directly from canonical bust refs (`fully_preserved`) + environment plate (`partially_preserved`).
     - **External image-model keyframes (SenseNova-U1.6) on close-ups/dialogue:** SenseNova-U1.6 is a *separate* image model whose facial proportions, markings, and line weight drift per seed; pinning a SenseNova frame as `first_frame_path` (`VISUAL_COND_TIMESTEP = 0.999`) overrides canonical bust refs on `[Shot 1]` and causes character-design jumps. Reserve SenseNova `first_frame_path` strictly for rare wide establishing shots (always native `1280×704` / `1344×768`, `fast_lora: "none"`, `cfg_scale: 4.0`, never 8-step `CFG=1.0` drafts, strictly visually QA'd, and never placing a summoned character in Frame 0 before their summon command).
8. **Swappable & stackable `.safetensors` LoRA selection table (check `rti_list_runners` first!):**
   Pass adapters via the `loras: [{ name, strength, start_step?, end_step? }]` parameter on `rti_generate_take` (all strictly `.safetensors`, filename-only, resolved in `minimax-h3/loras/` or `minimax-h3/`). **If a recommended LoRA is absent from `available_loras` — or if a runner returns `LORA_NOT_INSTALLED` — prompt the user to install it from the RTI Runner UI (LoRAs / Action & Anime Pack) or confirm proceeding without it.**

   | LoRA Filename | Repo / Source | Best For | Recommended Strength | Trigger Words | Notes |
   | :--- | :--- | :--- | :--- | :--- | :--- |
   | `minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors` | `lightx2v/Minimax-h3-Turbo` | Fast high-fidelity Ref2VA voice cloning & polish | `0.85` (action) – `1.0` (dialogue); `0.45–0.50` in Pass 2 | *(none)* | Default `video_shift: 12.0`, `audio_shift: 3.0`, `sampler: "euler"` |
   | `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | `lightx2v/Minimax-h3-Turbo` | Rapid Ref2VA previs / drafts | `1.0` | *(none)* | Default 4-step Ref2VA draft |
   | `H3_Combat_V2.safetensors` | `JOKER141/MiniMax-H3-Combat-Base-V2` | High-speed fight choreography, hit reactions, impacts | `0.5–0.8` (Pass 1 `0.7`, Pass 2 `0.5`) | *(empty)* natural; `prfight2` intense; `prfight2, prfin1` finishers | Finish strikes BEFORE spoken dialogue |
   | `H3_COMBAT_V3.safetensors` | `JOKER141/MiniMax-H3-Combat-Base-V2` | Latest Combat V3 action booster | `0.5–0.8` | `prfight2` / `prfin1` | Optional upgrade over V2 |
   | `h3_anime_lora.safetensors` | `JOKER141/H3-ANIME-LORA` | **Essential for 2D anime speed, sakuga energy & styling** (zero-LoRA loses anime animation speed!) | `0.55` (8-step Turbo Arm E); on 20-step Base **step-gated `0.65 [0..12)` → `0.25 [12..20)`** | *(none — zero trigger)* | Always step down to `0.25` on low-noise steps `12..20` to eliminate distracting bezel/hatching while keeping snappy sakuga speed |

9. **Two Proven MiniMax-H3 Anime Presets, High-Speed Micro-Cut Density & Beat-Time Budget:**
   - **Never stretch one action beat across 1.6–2.6s (causes slow-motion feather-floating even at 20 steps!):** MiniMax-H3's shortest grid clip is `5.125s` (`124` frames). Giving a single jump, knockback, coat removal, or smoke flyby `2+` seconds forces slow interpolation. Budget **`0.35–0.6s`** per strike/burst inside **`0.8–1.3s` rapid micro-cuts** (`3–4` cuts per `5.17s`–`6.58s` combat clip), AND trim dead tail frames (`trim_start`/`trim_end`) on non-dialogue action shots during `rti_stitch_takes` so fights stay deadly fast with zero slow pockets.
   - **Drop unnecessary dialogue on urgent combat counters (`ACTION → DIALOGUE`):** Complete physical strikes *before* spoken `<Audio>` syllables begin — and during high-urgency physical counters (ripping off a trap, speed blitzes), omit speech & `reference_audio_paths` completely so H3 maximizes limb velocity instead of freezing torsos for lip-sync.
   - **Preset A — Fast 8-Step Preview/Action (`~16 min / 10s`, Arm E fused stack):** Leave all three LoRAs active for the full 8-step run (no `start_step`/`end_step`):
     ```json
     {
       "model_id": "minimax-h3-ref2va-turbo-8step-int8.safetensors",
       "duration_sec": 10.13,
       "steps": 8,
       "video_shift": 12.0,
       "audio_shift": 3.0,
       "sampler": "euler",
       "loras": [
         { "name": "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors", "strength": 0.85 },
         { "name": "H3_Combat_V2.safetensors", "strength": 0.65 },
         { "name": "h3_anime_lora.safetensors", "strength": 0.55 }
       ]
     }
     ```
   - **Preset B — Full-Quality Base 20-Step (`~23–35 min / 5–7s @ 1280×704`, empirically best anime speed, biomechanics, clean cel-shading & voice timbre):** Omit Turbo and Combat LoRAs and **always run `h3_anime_lora.safetensors` step-gated (`0.65` on high-noise steps `0..12` → `0.25` on low-noise steps `12..20`)** for anime content (zero trigger word; per `JOKER141/H3-ANIME-LORA`, Combat LoRA is NOT required). **Why stepped `h3_anime_lora` beats both flat LoRA and zero-LoRA:** Real-time playback A/B testing proved that `h3_anime_lora` delivers a **huge positive boost in snappy anime motion speed and sakuga energy** compared to pure zero-LoRA Base, while stepping its strength down from `0.65` to `0.25` on low-noise steps `12..20` cleans up the flat-LoRA embossed/bezel diagonal hatching artifact so it is virtually unnoticeable at 24 fps. *(Also avoid scripting bright full-screen energy flashes on the very first frame after an internal hard cut.)*
     ```json
     {
       "model_id": "minimax-h3-ref2va-int8.safetensors",
       "width": 1280,
       "height": 704,
       "steps": 20,
       "video_shift": 12.0,
       "audio_shift": 3.0,
       "sampler": "res_multistep",
       "loras": [
         { "name": "h3_anime_lora.safetensors", "strength": 0.65, "start_step": 0, "end_step": 12 },
         { "name": "h3_anime_lora.safetensors", "strength": 0.25, "start_step": 12, "end_step": 20 }
       ]
     }
     ```
   - **WARNING — Do NOT drop Turbo during steps `0..5` of an 8-step Ref2VA run (Arm F):** Step-gating un-stabilized Combat+Anime LoRAs under `shift_v=12.0` on an 8-step schedule ran slower (`19m43s`), dropped opening `first_frame_path` framing, and caused blinding impact-flash washouts. Reserve `start_step`/`end_step` 2-stage schedules for 20-step Base runs.
10. **Strictly positive-only visual phrasing (and never mention `"typography"`/`"text"` on clean backdrops):** Never write negated visual words such as `"no tail"`, `"no animal ears"`, `"no second table"`, `"no crossfade"`, `"no extra people"`, or `"zero distortion"` — and never mention `"typography"`, `"logo"`, or `"text"` inside a prompt meant to be a clean text-free background plate — MiniMax-H3's text encoder leaks those named concepts directly into rendered pixels (hallucinating tails, extra props, or garbled letters). Describe only what *is* visibly present and steady in the scene.
11. **Single-speaker `<Audio 1>` isolation, vocal register matching, multi-GPU cluster routing & surgical FFmpeg post-production:**
    - Because MiniMax-H3 concatenates multiple `RefAudio` latents without Qwen3-VL audio embeddings, multi-speaker conditioning (`<Audio 1>` + `<Audio 2>`) bleeds toward `<Audio 1>` / generic voices when speakers have contrasting timbres. For maximum voice-cloning fidelity (especially breathy/whispered voices), **render each speaker's dialogue in separate shots where the active speaker is ALWAYS `<Audio 1>` alone** (`reference_audio_paths: [speaker_wav]`), and render pure-action / transitory bridge shots with **zero reference audio** (`reference_audio_paths: None`) so H3 never freezes limbs for lip-sync.
    - **Match scripted energy to the reference clip's acoustic register:** a hushed/breathy whispered reference must drive hushed/breathy lines — never shouting.
    - **Multi-GPU cluster routing & parallel seed rolling:** Always inspect online runners (`available_models`, `available_loras`) via `rti_list_runners`, stage refs directly to each node over LAN/VPN HTTP (`rti_prepare_webrtc_upload` with `normalize_audio_32k: true`, or auto-uploaded local paths), and fan out independent takes across all online GPUs simultaneously. On tricky physics/choreography shots (e.g., tethers, high-speed impacts), **run 2 different seeds in parallel across 2 GPU nodes** and pick the cleanest take — cutting iteration wall-clock in half! Always clean up temporary scratch directories on runners after delivery.
    - **Explicit HD resolution & automatic routing:** Always pass explicit 32px-aligned `width` & `height` (`1280`×`704` or `1344`×`768`) on `rti_generate_take` so HD renders don't default to `704×480`. When `runner_id` is omitted, the control plane automatically routes each job to online runners whose installed `.safetensors` models and `available_loras` satisfy the request.
    - **Mandatory post-render QA gate (`rti_inspect_take` + windowed timestamp grids):** Inspect every rendered take's 12-frame contact sheet PNG, extracted MP3 audio preview, exact `duration_sec`, and `motion_yavg` score before stitching. When auditing high-speed impacts or chained openings, call **`rti_inspect_take` with `start_sec`, `end_sec`, and `burn_timestamps: true`** to spot 3–6 frame glitches or pop-ins immediately right on the GPU runner.
    - **Native MCP stitching tricks (save full GPU re-renders — no custom scripts needed!):**
      - **Impact-flash frame splicing (zero re-render glitch fix):** If a raw H3 action clip has a brief 3–6 frame glitch (e.g., a character vanishing right before a crater appears) wedged between two blinding impact-flash frames, audit with `rti_inspect_take(start_sec, end_sec, burn_timestamps: true)` and include the same `asset_id` **twice** in `rti_stitch_takes.clips` with `trim_end` before the glitch and `trim_start` after it — erasing the glitch seamlessly across the flash with zero visible seam!
      - **Built-in silent disclaimer/title bumpers (`type: "title_card"`):** Add `{ type: "title_card", duration_sec: 2.5, title: "FAN-MADE AI CONTENT DISCLAIMER", body: "...", bg_color: "#08080D" }` directly inside `rti_stitch_takes.clips` (rendered with digital silence and zero `loudnorm`!).
      - **Score timing & per-clip explosion fades:** Use `score_start_sec` (`adelay`) to start the ACE Music V1 Flash soundtrack cleanly *after* intro + disclaimer bumpers, `score_trim_start_sec` (`atrim`) to skip score lead-in, and per-clip `fade_in_sec` / `fade_out_sec` (`0.20–0.25s`) on loud explosion transitions.
      - **Exact `-sseof -0.12` chained seam & pop-in trimming:** Match last-frame extraction (`-sseof -0.12`) by trimming the preceding clip at `dur - 0.125s` and starting the chained next clip at `0.042s` (`dedup_first_frame: true`). If a chained clip pops a character in at the frame edge around `+0.20s` before panning, trim the head cleanly to `+0.50–0.55s` for a crisp hard cut.
      - **Broadcast CFR hygiene (built into `rti_stitch_takes`):** Single-pass `filter_complex` (no intermediate `.mkv` concat drift), strict `-fps_mode cfr -r 24 -profile:v high -level:v 4.1 -pix_fmt yuv420p -c:a aac -b:a 192k -ar 48000 -movflags +faststart`, `aresample=48000` *after* every `loudnorm`, and `sidechaincompress` ducking. Shift all post-production ASS subtitle timestamps by the exact intro/disclaimer bumper offset and verify each line against the clip's extracted MP3!

### D. Duration Grid, Cinema Editing Transitions & ACE-Step 1.5 Music Scoring
1. **Configurable `5.0s–15.0s` Durations**: MiniMax H3 natively generates single-pass continuous multi-shot audio+video takes at `24 fps` aligned to its `17k + 5` frame grid (`124` frames = `5.17s`, `192` frames = `8.00s`, `243` frames = `10.13s`, `362` frames = `15.08s`) with synchronized `40 Hz` -> `32 kHz` stereo BigVGAN audio.
2. **Multi-Take Chaining (`rti_extract_continuation` -> `rti_stitch_takes`)**:
   - For longer sequences (> 15s), call **`rti_extract_continuation`** on Take `N` to obtain `frame_asset_id` and `audio_tail_asset_id`, pass them to Take `N + 1` (`first_frame_path`, `reference_audio_tail_path`), and set `dedup_first_frame: true` on chained takes in `rti_stitch_takes` to eliminate 1-frame hold seams.
3. **Generate Transitory Bridge Clips — Never Paper Over Abrupt Cuts With Manual Transitions:**
   - **Never** sprinkle generic `fadeblack` dips or manual FFmpeg wipes (`smoothleft`, `wipeleft`, `slideleft`) to disguise missing story beats, and **never** cut to a character in an unexplained physical state (e.g., showing a fighter rising from a crouch without first showing them dodge/fall/land, or cutting straight from an explosion to a calm room without showing dust settle!).
   - **Seam Continuity Audit Checklist (check every `Clip N end → Clip N+1 start` before rendering/stitching):**
     - *Postural / spatial bridge:* Whenever a character ends a beat mid-air, knocked back, or in a clash and starts the next beat on the ground or recovering, generate an explicit transitory action beat (*aerial vault → landing skid → rising up*, or *pushing up out of crater rubble*).
     - *Aftermath / atmospheric bridge:* After major explosions, blasts, or teleportation impacts, insert a short **`5.17s` pure-action / non-speaking (`reference_audio_paths: None`)** bridge clip (*crater dust settling → hero stepping calmly out of clearing smoke*) before cutting to the next dialogue close-up.
     - *Momentum / action continuity:* End sprint/chase shots on clean forward momentum (never empty air-slashes) and cut straight into the counter-attack or impact reaction.
   - Stitch the resulting sequence with **crisp theatrical hard cuts** (`transition: "cut"`, `dedup_first_frame: true` on chained takes, `audio_micro_fade_sec: 0.035`). Reserve **dissolves** (`transition: "dissolve"`, `transition_duration_sec: 0.35–0.5`) strictly for explicit time-passage montages on non-dark shots, and trim any black leader/tail frames from raw H3 takes via `trim_start` / `trim_end`.
4. **ACE Music V1 Flash FIRST (`rti_generate_music` / `ace-music-v1-flash.safetensors`) & Reference-Matched Soundtrack Iteration**:
   - **Always prefer `ace-music-v1-flash.safetensors` FIRST whenever it is installed on an online runner** (verified via `rti_list_runners`): ACE Music V1 Flash delivers substantially fuller wall-of-sound orchestral/hybrid production density, cleaner percussion, brass, strings, and vocals than `ace-step-1.5-turbo.safetensors`. Fall back to `ace-step-1.5-turbo.safetensors` only if `ace-music-v1-flash` is not installed on any online runner.
   - **Listen to the user's reference track directly before prompting:** When the user supplies a music reference clip/timestamp, trim that exact segment with FFmpeg and listen to it directly (`read_file` on the MP3) to nail BPM/half-time feel (e.g., heavy `78–82 BPM` half-time trailer groove vs fast `150+ BPM` rock), keyscale, instrumentation (e.g., haunting minor grand piano + soaring wordless female vocalise + continuous low-brass/rock wall of sound with zero dead silent drops), and generate 2–3 quick takes (`~15–20s` each on GPU), listening to every take before picking the winner!
   - Generate ONE coherent, full-length 48 kHz stereo soundtrack (`5s`–`600s`) using **`rti_generate_music`** (pure-Rust Candle ACE Music V1 Flash, strictly `.safetensors`-only).
   - Write concrete musical captions specifying instrumentation, texture, dynamics, tempo/feel, and continuous energy arc, along with `keyscale` (e.g. `"Eb minor"`, `"D minor"`), `bpm`, `timesignature`, and `lyrics: "[Instrumental]"` (for pure instrumentals/film scores with zero vocals) or structured lyrics for vocal songs.
   - Mix the generated WAV into the master video via `rti_stitch_takes`:
     - `score_audio_asset_id`: the ACE Music V1 Flash take ID or WAV filename
     - `normalize_audio: true` (matches diegetic clip levels via EBU R128 `loudnorm`)
     - `score_volume_db`: `-8` to `-12` (so music sits richly behind dialogue and breathes in silent shots)
     - `ducking: true` (automatic sidechain compression under speech/foley)
     - `clips[i].mute_audio: true` on vacuum space exteriors, title cards/disclaimers, and non-dialogue visual beats (prevents distilled H3 ambient rumble or `loudnorm` silence boosting from competing with or ducking the score!)
     - `score_mute_ranges`: `[{ start_sec, end_sec }]` whenever a smash-cut requires instant dead silence!
     - `upscale_4k_16_9: true` (or `rti_upscale_take` with `aspect_ratio: "16:9"`, `target_resolution: 2160`, `batch_size: 49`, `temporal_overlap: 9`, `tile_size: 1024`, `color_fix: "wavelet"`): runs the pure-Rust Candle + custom CUDA **SeedVR2** (`Comfy-Org/SeedVR2`, `.safetensors`-only) causal-sliced tiled super-resolution pass to restore video cleanly to exact `3840×2160` 16:9 4K (or `1920×1080` 1080p) with zero skin shimmer while preserving the master audio mix. On multi-GPU clusters with SeedVR2 installed on multiple nodes, split long 60s+ masters cleanly at shot boundaries across nodes in parallel for 2× faster 4K upscaling! (On 16 GB consumer GPUs, use `batch_size: 21–33`, `temporal_overlap: 5–9`, `tile_size: 768–1024`; always avoid `batch_size <= 13` on video with faces/pans.)
5. **Positive Visual Directives Only**:
   - Phrase framing positively (e.g., `"medium close-up foreground focus on Subject 1, clean bare riveted steel cell walls"` rather than negative constraints) and attach a Continuity Profile (`rti_upsert_profile`) to guard against forbidden terms.

### D2. Long-Horizon `pi-H3` Rolling Director & MovieRoll Streaming Prompt Contract
When directing multi-shot chains or uninterrupted **16s–60s continuous single-takes** on `minimax-h3-pi-4step-dwd-int8.safetensors`, use RTI's 5 MovieRoll-inspired long-horizon primitives:
1. **Zero-Roundtrip Dual-Head Latent Tail Chaining (`latent_tail_path`)**:
   - Every `pi-H3` DWD take automatically emits a compact `.safetensors` dual-head checkpoint (`take.latent_tail_asset_id`) containing modulo-5-aligned clean denoised `video_tail` (up to 22 frames / 7 latents), `audio_tail` (1.0s), and Shot-0 `sink_frame`.
   - Pass `latent_tail_path` (with `latent_tail_frames: 5` = 0.21s or `22` = 0.92s) alongside `first_frame_path` (for Qwen3-VL vision alignment) to eliminate H.264/Video-VAE generational decay and preserve live motion velocity across cuts. Trim the matching overlap (`5/24 = 0.208s` or `22/24 = 0.917s`) in `rti_stitch_takes`.
2. **Context Noise Augmentation (`context_noise_sigma`)**:
   - Set `context_noise_sigma: 0.02`–`0.05` on self-generated continuation clips (MovieRoll P5). The runner perturbs clean history latents deterministically while pinning AdaLN at `0.999`, preventing high-frequency overshoot, color shift, or washing out across deep chains.
3. **Sink + Recent + HieraKV Mid-Anchor Gating (`sink_frame_path`, `mid_anchor_paths`, `hierakv_shallow_blocks`)**:
   - Pass a matching-framing canonical anchor (`sink_frame_path`, either `.safetensors` or `.png`) to lock protagonist/set lighting and geometry across long chains and MultiDiffusion windows (e.g., passing the opening frame as `sink_frame_path` on an 18s+ MultiDiffusion take keeps lighting 100% locked across overlapping windows). Avoid passing a wide full-body character shot as `sink_frame_path` into a tight close-up of a different camera scale, as `FL2VA` cross-attention can ghost the full-body pose into the background. Optionally supply 1–3 event-middle frames via `mid_anchor_paths` with `hierakv_shallow_blocks: 6` so shallow DiT blocks (`0..6`) absorb broad lighting/context while deep blocks (`6..50`) attend strictly to `{Sink, Recent}`.
4. **Continuous Overlapping MultiDiffusion (`duration_sec: 16..60`, `window_prompts`, `window_overlap_sec`)**:
   - For uninterrupted single-take scenes > 15s (or multi-event continuous camera rollouts), pass `duration_sec` up to `60.0` and optional `window_prompts` (one prompt per phase). The runner blends modulo-5-aligned `10.13s` windows via raised-cosine velocity + DWD hidden-state averaging at every ODE step and decodes the entire take in a single seamless `SolH3DWDHead` + `BigVGAN` pass.
5. **Streaming Camera & Cadence Contract (MovieRoll Sec. 3.7)**:
   - On continuous multi-window rollouts, stick to one of two base camera behaviors per take:
     - **Static**: `The camera remains static, keeping [main subject] centered.`
     - **Tracking**: `The camera tracks [main subject], continuously keeping [main subject] centered.`
   - Avoid un-continuable trajectory dead-ends (zoom, dolly, crane, 360 orbit) inside continuous multi-window rollouts; reserve those for standalone hard-cut shots.
   - Use **continuable action cadence** (`steady`, `sustained`, `rhythmic`, `continuous`) rather than speed-spiking/terminating words (`frantically`, `explosively`, `concludes`), keep spoken dialogue to **14–19 clean words per 10s without `...` ellipsis gaps** for crisp lip sync, and summarize dense small background elements broadly to prevent temporal flicker.
6. **Closed-Loop Visual-Feedback Inspection (MovieRoll Sec. 7.1)**:
   - After every rendered take or continuous window, visually inspect the raw MP4 frames and spoken transcript directly before chaining the next segment—verifying gaze direction, spatial left/right orientation, lip-sync alignment, lighting, and face/set fidelity, and updating the next prompt to stay physically continuous with what actually rendered.

### E. Ming 3.0 TTS Prompting, Speed, Prosody & Paralinguistic Controls (`ming-3.0-tts-0.5b.safetensors`)
For standalone speech synthesis or zero-shot voice cloning (`enable_video: false`, `enable_speech: true`, `model_id: "ming-3.0-tts-0.5b.safetensors"`):

1. **Voice Selection**:
   - **Zero-Shot Voice Cloning**: Pass `reference_audio_path` (e.g., `"speaker_ref.wav"`) and optionally `reference_text` (exact transcript of the reference clip for higher-fidelity acoustic prompt-latent continuation).
   - **Built-In IP Voices**: Omit `reference_audio_path` and set `voice_id` to `"US_Emma"`, `"US_James"`, `"UK_George"`, `"UK_Charlotte"`, or `"US_Stella"`.
   - **Director Mode**: Omit `reference_audio_path` and `voice_id` and describe the desired speaker in `voice_description`.
2. **Native Speed & Prosody Controls (Work With Zero-Shot Cloning)**:
   - `speech_speed`: `"slow"` | `"medium"` | `"fast"` (maps natively to Ming 3.0's trained `"语速": "慢速" | "中速" | "快速"` caption without digital stretching).
   - `speed`: Optional numeric tempo multiplier (`0.25`–`4.0`, e.g., `0.88`) for pitch-preserving fine timing adjustments on top of native cadence.
   - `speech_pitch`: `"low"` | `"medium"` | `"high"` (`"基频"`).
   - `speech_volume`: `"low"` | `"medium"` | `"high"` (`"音量"`).
   - `emotion`: `"happy"`, `"sad"`, `"angry"`, `"surprised"`, `"fearful"`, `"disgusted"`, `"calm"`, `"neutral"`, or custom label (`"情感"`).
   - `speech_style` (or `voice_description` when cloning): Delivery style cue folded into `"风格"` while preserving `"IP": null` for reference voice identity.
3. **Inline Paralinguistic Tags & Word Emphasis**:
   - Supported trained inline tags inside `speech_prompt`: `[Breathing]`, `[Laughter]`, `[Sigh]`, `[Cough]`, `[Uhm]`, `[Surprise-ah]`, `[Surprise-oh]`, `[Dissatisfaction-hnn]`, `[Confirmation-en]`, `[Question-ei]`, `[Question-ah]`, `[Question-en]`, `[Question-oh]`, `[Question-huh]` (lowercase aliases like `[breath]`, `[laugh]`, `[sigh]`, `[pause]` are auto-normalized).
   - **Word emphasis**: Ming 3.0 does **not** have a trained `[emphasis]` tag (it is stripped), and **avoid ALL-CAPS words** (which split awkwardly in Qwen2.5 BPE and can slur consonants or add harsh onset static). Instead, use normal casing with punctuation/exclamation/pauses (e.g., `"Very great!"`) and place `[Breathing]` at natural clause/sentence boundaries rather than right before a hard consonant onset.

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
   - Always stream arbitrary-size videos via **direct LAN/VPN HTTP** (`GET http://<runner-lan-ip>:8787/assets/<id>`, configured via `RTI_RUNNER_ADVERTISE_URL`) or download locally via `rti_get_asset`. Never inline Base64 video data URIs. Use the runner's reachable LAN/VPN IP rather than `127.0.0.1` / `localhost` so links work from phones and other LAN devices.

### B. ChatGPT Interactive Widgets & Claude HTML Artifacts
- **Container**: Self-contained single-file HTML/CSS/JS bundle with `var(--token, fallback)` defaults so widgets render cleanly across standalone sandboxes.
- **In-Chat Follow-ups**: Extending a take, creating variations, and stitching sequences are triggered directly through chat prompts and MCP tool calls.

