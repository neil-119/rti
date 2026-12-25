export const RTI_MCP_INSTRUCTIONS = [
    'RTI MCP Server — Pure-Rust, strictly .safetensors-only local GPU media studio.',
    '',
    'MODEL SELECTION GUIDE (ask/guide the user before queueing video):',
    '- Video WITH native voice cloning (<Audio 1>) or multi-image character/world references (<Picture 1..9>): use `minimax-h3-ref2va-turbo-4step-int8.safetensors` (fast 4-step 768p Turbo, default when refs/audio are provided) or `minimax-h3-ref2va-turbo-8step-int8.safetensors` (higher fidelity 8-step v1.1 Turbo).',
    '- Fastest video WITHOUT voice cloning (T2VA / I2VA / FL2VA / 16-60s MovieRoll MultiDiffusion): use `minimax-h3-pi-4step-dwd-int8.safetensors` (default) or `minimax-h3-pi-2step-dwd-int8.safetensors` (ultra-fast draft). Do NOT pass reference_audio_path or reference_image_paths to pi-H3 DWD.',
    '- Still images & multi-reference keyframe editing (up to 4K): `sensenova-u1.6-int8-convrot.safetensors` via rti_generate_image / rti_edit_image.',
    '- Music / film scores (48 kHz stereo, 5-600s): ALWAYS prefer `ace-music-v1-flash.safetensors` FIRST whenever installed on an online runner (richer wall-of-sound orchestral/hybrid production density); fall back to `ace-step-1.5-turbo.safetensors` only if ACE Music V1 Flash is unavailable. Call via rti_generate_music.',
    '- Standalone TTS / zero-shot voice cloning (44.1 kHz): `ming-3.0-tts-0.5b` (enable_video: false, enable_speech: true).',
    '- 4K restoration / upscaling: Use **`span-modern-spanimation-2x.safetensors`** (`2x_ModernSpanimationV1.safetensors`, pure-Rust SPAN — preferred for 2D anime) or optional alternatives **`animesharp-v4-fast.safetensors`** / **`2x-AnimeSharpV4_RCAN.safetensors`** for **2D anime, cel-shaded animation, and illustration**. Use **`seedvr2-3b-int8-convrot.safetensors`** (video preset: batch_size=49, temporal_overlap=9, tile_size=1024, color_fix="wavelet") for **photorealistic, live-action, and 3D CGI** footage.',
    '- H3 FACE FIX (`rti_face_fix`): Whenever `rti_inspect_take` shows a distant/wide-shot character face (`< 120px` tall) with small-token eye or facial distortion, run `rti_face_fix` BEFORE upscaling (pure-Rust `.safetensors`-only V2V track-crop-refine-composite at `512x512` using the canonical `<Picture 1>` bust reference; preserves background & audio). Agents should proactively run it when relevant unless the user disables it (`enabled: false`).',
    '',
    'STRICT MINIMAX-H3 PROMPT FORMAT (required for pi-H3 1.5 and LightX2V Ref2VA Turbo):',
    '- T2VA / I2VA / FL2VA (pi-H3 1.5): For I2VA start line 1 with `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.` followed by a blank line, then strictly: `integrated_multimodal_description: [Shot 1] ...` (use `(S1)`/`(S2)` and `<d>[Language] Spoken text.</d>`), `overall_soundscape: ...` (or `N/A` if silent), and `non_diegetic_music: N/A` (generate music separately with ACE Music V1 Flash).',
    '- Ref2VA (LightX2V Ref2VA Turbo): Must use the exact 6-section format: `subject_definitions:` (binding every <Picture N> and <Audio 1..3>), `summary:`, `retention_analysis:`, `detailed_description:` (referencing <Picture N>, <Audio N>, and `<d>[Language] Spoken text.</d>`), `overall_soundscape:`, and `non_diegetic_music: N/A`.',
    '- Ref2VA ANTI-PAPER-DOLL, LAST-FRAME CONTINUATION & DIRECTING RULES (empirically verified): (1) Use tight, equal-head-scale bust portrait refs (`fully_preserved`) + environment plate (`partially_preserved`) and state equal stature symmetrically — never stiff full-body studio A-poses. (2) DEFAULT TO LAST-FRAME CONTINUATION ON CONTINUOUS SCENES: Whenever Shot N+1 continues the same clash, weapon/prop contact, crater aftermath, or spatial layout from Shot N, ALWAYS chain from Shot N\'s clean final frame via `rti_extract_continuation` -> `first_frame_path` (plus optional `reference_audio_tail_path`) TOGETHER WITH canonical `reference_image_paths` bust/set plates, and pass `dedup_first_frame: true` in `rti_stitch_takes` — never let H3 invent continuous scenes from scratch (prevents weapon morphs, dropped props, scale shifts, and teleporting crowds). Exact Ref2VA indexing: `first_frame_path` is automatically prepended as `<Picture 1>` (`fully_preserved` opening frame of [Shot 1]) and `reference_image_paths[0..]` become `<Picture 2>`, `<Picture 3>`, etc.; verify the trailing frame is sharp/smear-free before chaining. Omit `first_frame_path` only on intentional hard cuts to a different camera setup/reaction close-up/location (render those pure Ref2VA), and NEVER pin an external SenseNova-U1.6 image as `first_frame_path` on character close-ups/dialogue (different model -> face/line-weight jump; reserve SenseNova keyframes strictly for rare wide blocking shots at native `1280x704`, `fast_lora: "none"`, `cfg_scale: 4.0`, strictly visually QAed). (3) Transitory bridge clips over manual transitions: Audit every Clip N->N+1 seam and NEVER use manual FFmpeg wipes (`smoothleft`/`wipeleft`) or `fadeblack` to mask missing beats, and never cut to an unexplained physical state (e.g. rising from a crouch/rubble without showing the dodge/fall/landing, or jumping from an explosion to a calm room without a dust-settling bridge clip) — generate explicit transitory bridge beats (with zero reference audio) so every seam is a crisp theatrical hard cut. (4) Tight-cut sakuga, flash-steps & directional physics: replace multi-second running cycles ("Naruto runs") with 0.35s kick-off -> instant flash-step vanish -> rapid scorched-stone wake; keep melee swings focused on real steel-spark contact (no off-canon energy beams or empty air-slashes); match pull/knockback direction 1:1 across cuts within 0.5-1.0s with visible cause-and-effect (never unearned recoil or defenders facing away); and respect the 32x32px DiT patch limit (describe flying cards/coins/needles as razor-thin glowing energy darts; show real cards only in extreme close-ups of fingers). (5) High-speed micro-cut density: never stretch a single jump, knockback, or smoke wake across 2+ seconds — pack 3-4 rapid micro-cuts (0.8-1.3s per beat, 0.35-0.6s per impact) per 5-6.5s combat shot, trim dead action tails in stitching, omit speech/ref-audio on urgent combat counters, and always finish strikes BEFORE spoken dialogue begins. (6) Single-speaker <Audio 1> isolation & QA gate: render each speaker in separate shots as <Audio 1> alone (`reference_audio_paths: [speaker_wav]`, true 32 kHz stereo <= 15s) and match scripted energy to the ref acoustic register (breathy ref -> whispered lines); render pure-action/bridge shots with zero reference audio; stitch single-pass with exact `atrim=0:${vdurFmt}`; visually/aurally QA every shot via `rti_inspect_take` and cross-shot character grids before delivery. (7) Strictly positive-only phrasing — never negated visual terms and never mention "typography"/"text" on clean background plates.',
    '- SWAPPABLE MINIMAX-H3 LORAS (`loras` param on `rti_generate_take`): Check `available_loras` in `rti_list_runners` first. Supported .safetensors LoRAs: `minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors` (0.85-1.0), `H3_Combat_V2.safetensors` / `H3_COMBAT_V3.safetensors` (0.5-0.8, triggers: empty / `prfight2` / `prfight2, prfin1`), and `h3_anime_lora.safetensors` (zero trigger, 2D anime sakuga motion/style). Two proven presets: (A) Fast 8-step (`euler`, `shift_v: 12.0`, `shift_a: 3.0`): single-pass fused `turbo_8step_v1.1 @ 0.85` + `H3_Combat_V2 @ 0.65` + `h3_anime_lora @ 0.55` (do NOT drop Turbo on steps 0..5 of an 8-step run); (B) Full-quality Base 20-step (`res_multistep`, `shift_v: 12.0`, `shift_a: 3.0`, 1280x704): step-gated `h3_anime_lora` (`0.65` on steps `0..12` -> `0.25` on steps `12..20`) ONLY (NO Turbo, NO Combat LoRA required) — stepping down on low-noise steps prevents embossed/bezel cross-hatching on fast-motion/post-cut 4-frame temporal latent tokens (also avoid bright full-screen flashes on the first frame after an internal hard cut). If missing or `LORA_NOT_INSTALLED`, prompt the user to install from RTI Runner UI (Action & Anime Pack).',
    '- WEBRTC P2P ASSET STAGING (ZERO MEDIA BYTES THROUGH MCP SERVER): Never send reference images or voice WAVs through the MCP server. Call `rti_prepare_webrtc_upload` to get the target runner WebRTC signaling descriptor, then transfer files peer-to-peer over the established WebRTC DataChannel (via `rti-runner upload --file <path> --asset-id <id> [--runner-id <id> | --all-runners] [--normalize-audio-32k]` or the browser WebRTC uploader widget). Passing `normalize_audio_32k: true` auto-normalizes voice refs to true 32 kHz stereo <= 15s inside the runner enclave.',
    '- CAPABILITY-AWARE ROUTING, HD RESOLUTION & POST-PRODUCTION QA: Pass explicit 32px-aligned `width` and `height` (e.g. `1280`x`704` or `1344`x`768`) on `rti_generate_take` so HD renders do not fall back to `704x480`. When `runner_id` is omitted, the control plane automatically routes jobs to online runners whose installed `.safetensors` models and `available_loras` match the request. Before final assembly, call `rti_inspect_take` to generate a 12-frame contact sheet, audio preview, exact duration, and `motion_yavg` score. Use `rti_stitch_takes` with `subtitles` cues to burn in styled post-production captions (runs locally on `server/` or as a runner-side FFmpeg job on Cloud MCP).',
    '- Align durations to the 17k+5 frame grid at 24 fps (~5.17s, 10.13s, 15.08s) and resolutions to multiples of 32 (e.g. 960x544, 1280x704, 1344x768).',
    '- Strictly .safetensors-only; never specify .ckpt/.pt/.bin/.pth/.pickle.'
].join('\n');
export const VALID_CLIP_TRANSITIONS = [
    'cut',
    'dissolve',
    'wipeleft',
    'wiperight',
    'smoothleft',
    'smoothright',
    'slideleft',
    'slideright',
    'circleopen',
    'circleclose',
    'fadeblack'
];
export const MCP_RESOURCES = [
    {
        uri: 'rti://runners',
        name: 'Active GPU Runners',
        description: 'List of active local GPU runners, VRAM metrics, and verified .safetensors model inventory.',
        mimeType: 'application/json'
    },
    {
        uri: 'rti://takes',
        name: 'Takes Library',
        description: 'Flat media library of all generated and in-progress takes, prompts, and output asset links.',
        mimeType: 'application/json'
    },
    {
        uri: 'rti://catalog',
        name: 'Model Weights Catalog',
        description: 'Supported .safetensors model checkpoints and quantization profiles.',
        mimeType: 'application/json'
    }
];
export const MCP_TOOLS = [
    {
        name: 'rti_list_runners',
        description: 'List registered local GPU desktop runners, their online/offline status, VRAM/GPU capabilities, and verified .safetensors model inventory.',
        inputSchema: {
            type: 'object',
            properties: {}
        }
    },
    {
        name: 'rti_get_model_catalog',
        description: 'Return the catalog of supported .safetensors model checkpoints and quantization presets. Strictly enforces the .safetensors-only policy.',
        inputSchema: {
            type: 'object',
            properties: {}
        }
    },
    {
        name: 'rti_generate_take',
        description: 'Enqueue a video/audio/keyframe generation take on an available local GPU runner (.safetensors only). Model choice: use `minimax-h3-ref2va-turbo-4step-int8.safetensors` (or `8step`) whenever you need native `<Audio 1>` voice cloning or multi-image `<Picture 1..9>` consistency; use `minimax-h3-pi-4step-dwd-int8.safetensors` (or `2step`) for fastest video without voice cloning. Follow strict MiniMax-H3 structured prompt formatting.',
        inputSchema: {
            type: 'object',
            required: ['prompt'],
            properties: {
                label: { type: 'string', description: 'Human-readable shot title (e.g., "Shot 1 - Opening Pitch")' },
                prompt: {
                    type: 'string',
                    description: 'Strict MiniMax-H3 structured prompt. For pi-H3 1.5 (FL2VA/I2VA): optional alignment line (`For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`) + `integrated_multimodal_description: [Shot 1] ...` + `overall_soundscape: ...` + `non_diegetic_music: N/A`. For LightX2V Ref2VA Turbo / Base Ref2VA: 6 sections (`subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:`, `overall_soundscape:`, `non_diegetic_music: N/A`), using equal-head-scale bust refs (`fully_preserved`), explicit stature parity, `partially_preserved` environments, pure Ref2VA (omit SenseNova `first_frame_path` on close-ups/dialogue), tight-cut sakuga (no wide full-body sprint cycles or empty air-slashes; flying tiny props as razor-thin energy streaks/darts, real cards only in extreme close-ups of fingers), explicit transitory bridge beats for state changes, single-speaker `<Audio 1>` isolation, timed cuts (`[Shot 2] At 00:02.400, the camera cuts to...`), and strictly positive-only phrasing. Put spoken lines inside `<d>[Language] ...</d>` with `(S1)`.'
                },
                action: { type: 'string', description: 'Generation action (default: "Generate")' },
                runner_id: { type: 'string', description: 'Optional specific runner ID' },
                model_id: {
                    type: 'string',
                    description: 'Model checkpoint (.safetensors only). Auto-selects `minimax-h3-ref2va-turbo-4step-int8.safetensors` when reference_audio_path or reference_image_paths is passed, otherwise `minimax-h3-pi-4step-dwd-int8.safetensors`. Use `minimax-h3-ref2va-turbo-8step-int8.safetensors` for higher-fidelity voice cloning.'
                },
                aspect_ratio: {
                    type: 'string',
                    enum: ['16:9', '9:16', '1:1', '2.39:1'],
                    description: 'Aspect ratio framing (default: "16:9")'
                },
                width: {
                    type: 'integer',
                    minimum: 256,
                    maximum: 2048,
                    description: 'Explicit output video width in pixels (multiple of 32, e.g. 960, 1280, or 1344 for HD; overrides aspect_ratio default 704x480).'
                },
                height: {
                    type: 'integer',
                    minimum: 256,
                    maximum: 2048,
                    description: 'Explicit output video height in pixels (multiple of 32, e.g. 544, 704, or 768 for HD; overrides aspect_ratio default 704x480).'
                },
                camera_movement: {
                    type: 'string',
                    enum: ['static', 'pan_right', 'pan_left', 'zoom_in', 'tracking'],
                    description: 'Camera framing & movement preset (default: "static")'
                },
                seed: {
                    type: 'integer',
                    description: 'Optional deterministic seed for visual style consistency across chained takes'
                },
                reference_image_paths: {
                    type: 'array',
                    items: { type: 'string' },
                    description: 'Optional character/style reference images (<Picture 1..9>). Requires Ref2VA (`minimax-h3-ref2va-turbo-4step-int8.safetensors` or `8step`, auto-selected if model_id omitted); unsupported on pi-H3 DWD.'
                },
                reference_audio_path: {
                    type: 'string',
                    description: 'Optional <Audio 1> voice-cloning/lip-sync WAV (<= 15s). Requires Ref2VA (`minimax-h3-ref2va-turbo-4step-int8.safetensors` or `8step`, auto-selected if model_id omitted); unsupported on pi-H3 DWD.'
                },
                reference_audio_paths: {
                    type: 'array',
                    items: { type: 'string' },
                    description: 'Optional list of up to 3 reference voice WAVs (<Audio 1>, <Audio 2>, <Audio 3>, each true 32 kHz stereo <= 15s). Requires Ref2VA.'
                },
                loras: {
                    type: 'array',
                    description: 'Optional stackable/step-gated .safetensors LoRA adapters (filename-only, resolved in minimax-h3/loras/). Supported: `minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors`, `H3_Combat_V2.safetensors` (triggers: `prfight2`, `prfin1`), `H3_COMBAT_V3.safetensors`, `h3_anime_lora.safetensors` (zero trigger — essential for snappy 2D anime speed; on 20-step Base step-gate `0.65 [0..12)` -> `0.25 [12..20)` to suppress embossed/bezel hatching while preserving sakuga velocity). If missing, runner returns `LORA_NOT_INSTALLED`.',
                    items: {
                        type: 'object',
                        required: ['name'],
                        properties: {
                            name: { type: 'string', description: 'Filename-only .safetensors LoRA name (no path separators).' },
                            strength: { type: 'number', description: 'Adapter strength (-2.0 to 2.0, default 1.0).' },
                            start_step: { type: 'integer', description: 'Optional inclusive start denoising step for 2-stage schedules.' },
                            end_step: { type: 'integer', description: 'Optional exclusive end denoising step for 2-stage schedules.' }
                        }
                    }
                },
                video_shift: {
                    type: 'number',
                    description: 'Optional video flow-shift override (1.0-20.0; default 12.0 for Ref2V/Base, 6.0 for FL2VA 768p Turbo).'
                },
                audio_shift: {
                    type: 'number',
                    description: 'Optional audio flow-shift override (1.0-10.0; default 3.0).'
                },
                sampler: {
                    type: 'string',
                    enum: ['auto', 'euler', 'res_multistep'],
                    description: 'Optional sampler override (`auto` picks `euler` when Turbo/DWD active, `res_multistep` otherwise).'
                },
                reference_audio_tail_path: {
                    type: 'string',
                    description: 'Optional trailing ~0.25s WAV audio tail from previous take for seamless SFX/room-tone continuity'
                },
                first_frame_path: {
                    type: 'string',
                    description: 'Initial frame image path for seamless shot continuation (RECOMMENDED by default whenever Shot N+1 continues the same clash, prop/weapon contact, crater, or layout from Shot N: extract the clean final frame via rti_extract_continuation and pass together with canonical reference_image_paths; in Ref2VA, first_frame_path becomes <Picture 1> and reference_image_paths shift to <Picture 2..>, and pass dedup_first_frame: true in rti_stitch_takes).'
                },
                last_frame_path: {
                    type: 'string',
                    description: 'Optional final frame image/video path for first-last-frame-to-video (FL2VA / pi-H3 DWD) conditioning'
                },
                context_noise_sigma: {
                    type: 'number',
                    description: 'MovieRoll P5 context noise sigma (0.0-0.25) applied to clean visual history latents while pinning AdaLN timestep at 0.999.'
                },
                latent_tail_path: {
                    type: 'string',
                    description: 'Dual-head zero-roundtrip continuation: `.safetensors` latent tail asset ID from previous take.'
                },
                latent_tail_frames: {
                    type: 'integer',
                    description: 'Modulo-5 aligned trailing frames to condition from latent_tail_path.'
                },
                emit_latent_tail: {
                    type: 'boolean',
                    description: 'Save a `.safetensors` dual-head latent tail checkpoint alongside the output MP4.'
                },
                sink_frame_path: {
                    type: 'string',
                    description: 'MovieRoll Sink+Recent: Shot-0 anchor image or `.safetensors` checkpoint.'
                },
                mid_anchor_paths: {
                    type: 'array',
                    items: { type: 'string' },
                    description: 'MovieRoll HieraKV: optional mid-anchor images or `.safetensors` checkpoints.'
                },
                hierakv_shallow_blocks: {
                    type: 'integer',
                    description: 'MovieRoll HieraKV shallow block cutoff (1-49; default 6).'
                },
                window_prompts: {
                    type: 'array',
                    items: { type: 'string' },
                    description: 'Continuous MultiDiffusion: optional ordered per-window event prompts for >15s single-take videos.'
                },
                window_overlap_sec: {
                    type: 'number',
                    description: 'Continuous MultiDiffusion: raised-cosine overlap duration in seconds (default 2.33s).'
                },
                enable_scene_cuts: {
                    type: 'boolean',
                    description: 'Allow internal scene cuts on non-continuation takes (default: false)'
                },
                duration_sec: {
                    type: 'number',
                    description: 'Target clip duration in seconds'
                },
                lyrics: { type: 'string', description: 'Optional lyrics for music generation' },
                bpm: { type: 'integer', description: 'Optional tempo in BPM (30-300)' },
                keyscale: { type: 'string', description: 'Optional musical key & mode' },
                timesignature: { type: 'string', description: 'Optional time signature' },
                vocal_language: { type: 'string', description: 'Optional vocal language code' },
                shift: { type: 'number', description: 'Optional flow-matching shift' },
                infer_method: { type: 'string', enum: ['ode', 'sde'], description: 'Optional sampling method' },
                steps: { type: 'integer', description: 'Optional denoising step count (1-50)' },
                enable_video: { type: 'boolean', description: 'Generate video frames (default: true; false for TTS)' },
                enable_speech: { type: 'boolean', description: 'Generate dialogue/speech audio track' },
                speech_prompt: { type: 'string', description: 'Spoken dialogue text when enable_speech is true' },
                speech_speed: { type: 'string', enum: ['slow', 'medium', 'fast'] },
                speed: { type: 'number' },
                speech_pitch: { type: 'string', enum: ['low', 'medium', 'high'] },
                speech_volume: { type: 'string', enum: ['low', 'medium', 'high'] },
                emotion: { type: 'string' },
                speech_style: { type: 'string' },
                voice_id: {
                    type: 'string',
                    enum: ['US_Emma', 'US_James', 'UK_George', 'UK_Charlotte', 'US_Stella']
                },
                reference_text: { type: 'string' },
                voice_description: { type: 'string' },
                quant: { type: 'string' },
                profile_id: { type: 'string' }
            }
        }
    },
    {
        name: 'rti_generate_music',
        description: 'Generate a cohesive 48 kHz stereo soundtrack, cinematic score, or vocal song using pure-Rust Candle. ALWAYS prefer ACE Music V1 Flash (`ace-music-v1-flash.safetensors`, default) FIRST whenever installed on an online runner for richer full-density production; fall back to ACE-Step 1.5 Turbo (`ace-step-1.5-turbo.safetensors`) only when ACE Music V1 Flash is unavailable.',
        inputSchema: {
            type: 'object',
            required: ['prompt'],
            properties: {
                label: { type: 'string', description: 'Human-readable track title' },
                prompt: { type: 'string', description: 'Rich musical caption describing instrumentation and mood' },
                model_id: { type: 'string', description: 'Optional .safetensors music model ID' },
                model: { type: 'string', description: 'Alias for model_id' },
                lyrics: { type: 'string', description: 'Optional lyrics; omit or pass "[Instrumental]"' },
                duration_sec: { type: 'number', description: 'Target duration in seconds (5.0 to 600.0; default: 60.0)' },
                duration_seconds: { type: 'number', description: 'Alias for duration_sec' },
                bpm: { type: 'integer', description: 'Optional tempo in BPM (30 to 300)' },
                keyscale: { type: 'string', description: 'Optional musical key & scale' },
                timesignature: { type: 'string', description: 'Optional time signature ("2", "3", "4", "4/4", or "6")' },
                vocal_language: { type: 'string', description: 'Optional vocal language code' },
                shift: { type: 'number', description: 'Flow-matching shift' },
                infer_method: { type: 'string', enum: ['ode', 'sde'] },
                seed: { type: 'integer', description: 'Optional deterministic seed' },
                reference_audio_path: { type: 'string', description: 'Optional reference audio WAV filename' },
                runner_id: { type: 'string', description: 'Optional specific runner ID' }
            }
        }
    },
    {
        name: 'rti_upscale_take',
        description: 'Upscale and restore a generated video or image take using pure-Rust Candle (.safetensors-only). Choose by visual domain: use `span-modern-spanimation-2x.safetensors` (`2x_ModernSpanimationV1.safetensors`) or `animesharp-v4-fast.safetensors` (`2x-AnimeSharpV4_Fast_RCAN_PU.safetensors` / `2x-AnimeSharpV4_RCAN.safetensors`) for **2D anime / cel-shaded animation** (much faster, clean anime eyes & ink lines, zero speckles); use `seedvr2-3b-int8-convrot.safetensors` (recommended video preset: batch_size=49, temporal_overlap=9, tile_size=1024, color_fix="wavelet") for **photorealistic / live-action / 3D CGI** footage.',
        inputSchema: {
            type: 'object',
            properties: {
                source_take_id: { type: 'string' },
                source_asset_id: { type: 'string' },
                label: { type: 'string' },
                model_id: { type: 'string' },
                upscale_factor: { type: 'number' },
                target_resolution: { type: 'integer' },
                aspect_ratio: { type: 'string' },
                tile_size: { type: 'integer', minimum: 256, maximum: 2048 },
                tile_overlap: { type: 'integer' },
                color_fix: { type: 'string', enum: ['wavelet', 'adain', 'none'] },
                batch_size: { type: 'integer', minimum: 1, maximum: 97 },
                temporal_overlap: { type: 'integer', minimum: 0, maximum: 32 },
                steps: { type: 'integer' },
                seed: { type: 'integer' },
                runner_id: { type: 'string' }
            }
        }
    },
    {
        name: 'rti_face_fix',
        description: 'Pure-Rust `.safetensors`-only H3 Face Fix (V2V track-crop-refine-composite): fixes small/distant character faces (< 120px tall) that suffer from 16x16 DiT token starvation in wide shots. Crops and scales the tracked face/head box up to 512x512, runs a fast low-denoise MiniMax-H3 Ref2VA V2V pass anchored to the character bust reference (<Picture 1>), and blends it back with a cosine-feathered elliptical mask while preserving background and audio. Run before SPAN/SeedVR2 upscaling whenever relevant, or pass `enabled: false` to skip.',
        inputSchema: {
            type: 'object',
            properties: {
                enabled: {
                    type: 'boolean',
                    description: 'Toggle H3 Face Fix on/off (default: true). When false, returns the source take unchanged.'
                },
                source_take_id: { type: 'string', description: 'Completed take ID to refine' },
                source_asset_id: { type: 'string', description: 'Direct source MP4 filename (alternative to source_take_id)' },
                reference_image_path: {
                    type: 'string',
                    description: 'Canonical character bust reference image filename (<Picture 1>) staged in the runner enclave'
                },
                prompt: {
                    type: 'string',
                    description: 'Optional positive Ref2VA portrait prompt describing the character face/eyes/markings'
                },
                start_sec: { type: 'number', description: 'Optional window start time in seconds (default 0.0)' },
                end_sec: { type: 'number', description: 'Optional window end time in seconds (default full clip)' },
                start_box: {
                    type: 'array',
                    items: { type: 'number' },
                    description: 'Normalized starting crop box [cx, cy, w, h] in 0..1 coordinates (default [0.5, 0.25, 0.32, 0.45])'
                },
                end_box: {
                    type: 'array',
                    items: { type: 'number' },
                    description: 'Optional normalized ending crop box [cx, cy, w, h] linearly interpolated across [start_sec..end_sec) to track zooms/pans'
                },
                crop_size: { type: 'integer', minimum: 256, maximum: 768, description: 'Square V2V crop resolution (multiple of 32, default 512)' },
                denoise_strength: { type: 'number', minimum: 0.15, maximum: 0.85, description: 'Partial-noise V2V denoise strength (default 0.45)' },
                steps: { type: 'integer', minimum: 2, maximum: 24, description: 'V2V denoising steps (default 8 with Turbo LoRA)' },
                use_anime_lora: { type: 'boolean', description: 'Include h3_anime_lora.safetensors when installed (default true)' },
                seed: { type: 'integer' },
                label: { type: 'string' },
                runner_id: { type: 'string' }
            }
        }
    },
    {
        name: 'rti_generate_image',
        description: 'Generate a still image (up to native 4K) using pure-Rust Candle SenseNova-U1.6-8B-MoT (.safetensors-only).',
        inputSchema: {
            type: 'object',
            required: ['prompt'],
            properties: {
                prompt: { type: 'string' },
                label: { type: 'string' },
                model_id: { type: 'string' },
                fast_lora: { type: 'string', enum: ['4step', '8step', 'none'] },
                lora_strength: { type: 'number' },
                aspect_ratio: { type: 'string' },
                width: { type: 'integer' },
                height: { type: 'integer' },
                pixel_budget: { type: 'integer' },
                steps: { type: 'integer' },
                cfg_scale: { type: 'number' },
                cfg_norm: { type: 'string', enum: ['none', 'global', 'channel', 'cfg_zero_star'] },
                timestep_shift: { type: 'number' },
                seed: { type: 'integer' },
                runner_id: { type: 'string' }
            }
        }
    },
    {
        name: 'rti_edit_image',
        description: 'Edit an existing image or synthesize a new composition conditioned on 1+ reference images using pure-Rust Candle SenseNova-U1.6-8B-MoT (.safetensors-only).',
        inputSchema: {
            type: 'object',
            required: ['prompt'],
            properties: {
                prompt: { type: 'string' },
                source_take_id: { type: 'string' },
                source_asset_id: { type: 'string' },
                reference_image_paths: { type: 'array', items: { type: 'string' } },
                label: { type: 'string' },
                model_id: { type: 'string' },
                fast_lora: { type: 'string', enum: ['4step', '8step', 'none'] },
                lora_strength: { type: 'number' },
                aspect_ratio: { type: 'string' },
                width: { type: 'integer' },
                height: { type: 'integer' },
                pixel_budget: { type: 'integer' },
                steps: { type: 'integer' },
                cfg_scale: { type: 'number' },
                img_cfg_scale: { type: 'number' },
                cfg_norm: { type: 'string', enum: ['none', 'global', 'channel', 'cfg_zero_star'] },
                timestep_shift: { type: 'number' },
                seed: { type: 'integer' },
                runner_id: { type: 'string' }
            }
        }
    },
    {
        name: 'rti_upsert_profile',
        description: 'Create or update a persistent Continuity Profile (character/set bible, forbidden_terms, audio_policy, reference images, voice ref, default seed).',
        inputSchema: {
            type: 'object',
            properties: {
                id: { type: 'string', description: 'Stable profile slug/ID' },
                name: { type: 'string', description: 'Human-readable profile title' },
                character_bible: { type: 'string' },
                set_bible: { type: 'string' },
                audio_policy: { type: 'string', enum: ['default', 'diegetic_only'] },
                forbidden_terms: { type: 'array', items: { type: 'string' } },
                reference_image_paths: { type: 'array', items: { type: 'string' } },
                voice_ref_audio: { type: 'string' },
                default_seed: { type: 'integer' }
            }
        }
    },
    {
        name: 'rti_get_profile',
        description: 'Fetch a Continuity Profile by ID.',
        inputSchema: {
            type: 'object',
            required: ['id'],
            properties: { id: { type: 'string' } }
        }
    },
    {
        name: 'rti_list_profiles',
        description: 'List all saved Continuity Profiles for the workspace.',
        inputSchema: { type: 'object', properties: {} }
    },
    {
        name: 'rti_get_job_status',
        description: 'Check live generation progress, current pipeline stage, step/chunk counters, ETA, and output asset_id for a job_id or take_id.',
        inputSchema: {
            type: 'object',
            required: ['id'],
            properties: { id: { type: 'string' } }
        }
    },
    {
        name: 'rti_list_takes',
        description: 'List generated and in-progress takes in the flat media library.',
        inputSchema: {
            type: 'object',
            properties: {
                status: { type: 'string', description: 'Optional status filter' },
                limit: { type: 'integer', description: 'Optional max take count' }
            }
        }
    },
    {
        name: 'rti_get_asset',
        description: 'Retrieve playback URL and local file path for a completed take or asset_id.',
        inputSchema: {
            type: 'object',
            properties: {
                id: { type: 'string', description: 'A take_id or asset filename' },
                asset_id: { type: 'string', description: 'Alias for id' }
            }
        }
    },
    {
        name: 'rti_stitch_takes',
        description: 'Stitch an ordered list of preferred take IDs or asset filenames into a single rendered master MP4 via FFmpeg, and return the new master Take and asset URL.',
        inputSchema: {
            type: 'object',
            properties: {
                take_ids: { type: 'array', items: { type: 'string' } },
                clips: {
                    type: 'array',
                    items: {
                        type: 'object',
                        properties: {
                            type: {
                                type: 'string',
                                enum: ['clip', 'title_card'],
                                description: 'Entry kind (default "clip"; use "title_card" for silent dark disclaimer/title bumpers)'
                            },
                            take_id: { type: 'string' },
                            asset_id: { type: 'string' },
                            trim_start: { type: 'number' },
                            trim_end: { type: 'number' },
                            fade_in_sec: {
                                type: 'number',
                                description: 'Optional per-clip audio fade-in duration override (e.g. 0.20s after loud explosion)'
                            },
                            fade_out_sec: {
                                type: 'number',
                                description: 'Optional per-clip audio fade-out duration override (e.g. 0.30s on intro or 0.25s on explosion)'
                            },
                            transition: { type: 'string', enum: [...VALID_CLIP_TRANSITIONS] },
                            transition_duration_sec: { type: 'number' },
                            dedup_first_frame: { type: 'boolean' },
                            mute_audio: { type: 'boolean' },
                            duration_sec: {
                                type: 'number',
                                description: 'Duration in seconds when type="title_card" (e.g. 2.5)'
                            },
                            title: { type: 'string', description: 'Heading text when type="title_card"' },
                            body: { type: 'string', description: 'Body text lines (newline-separated) when type="title_card"' },
                            bg_color: { type: 'string', description: 'Hex background color when type="title_card" (default "#08080D")' }
                        }
                    }
                },
                label: { type: 'string' },
                transition: { type: 'string', enum: [...VALID_CLIP_TRANSITIONS, 'crossfade'] },
                crossfade_duration_sec: { type: 'number' },
                normalize_audio: { type: 'boolean' },
                audio_micro_fade_sec: { type: 'number' },
                score_audio_asset_id: { type: 'string' },
                score_start_sec: {
                    type: 'number',
                    description: 'Optional timeline offset in seconds when the score begins (e.g. 9.083 after intro + disclaimer bumper)'
                },
                score_trim_start_sec: {
                    type: 'number',
                    description: 'Optional source audio start offset in seconds inside the score track (e.g. 2.5 to skip score lead-in)'
                },
                score_volume_db: { type: 'number' },
                ducking: { type: 'boolean' },
                score_mute_ranges: {
                    type: 'array',
                    items: {
                        type: 'object',
                        required: ['start_sec', 'end_sec'],
                        properties: {
                            start_sec: { type: 'number' },
                            end_sec: { type: 'number' }
                        }
                    }
                },
                subtitles: {
                    type: 'array',
                    description: 'Optional timed post-production subtitle cues burned into the stitched MP4 via ASS styling (never rely on AI-rendered text for dialogue captions).',
                    items: {
                        type: 'object',
                        required: ['start_sec', 'end_sec', 'text'],
                        properties: {
                            start_sec: { type: 'number', description: 'Cue start timestamp in seconds on the stitched timeline' },
                            end_sec: { type: 'number', description: 'Cue end timestamp in seconds on the stitched timeline' },
                            text: { type: 'string', description: 'Subtitle line text' },
                            speaker: { type: 'string', description: 'Optional speaker name for consistent color-tinted outline styling' },
                            style: { type: 'string', enum: ['default', 'emphasis', 'whisper'] }
                        }
                    }
                },
                subtitle_font_size: {
                    type: 'integer',
                    minimum: 16,
                    maximum: 96,
                    description: 'Optional ASS subtitle font size (auto-scaled to output resolution if omitted)'
                },
                runner_id: {
                    type: 'string',
                    description: 'Optional target runner ID when dispatching runner-side FFmpeg stitching (e.g. via Cloud MCP)'
                },
                upscale_4k_16_9: { type: 'boolean' },
                upscale_with_seedvr2: { type: 'boolean' },
                upscale_model_id: { type: 'string' },
                upscale_target_resolution: { type: 'integer' },
                upscale_aspect_ratio: { type: 'string' },
                upscale_tile_size: { type: 'integer' },
                upscale_color_fix: { type: 'string', enum: ['wavelet', 'adain', 'none'] },
                upscale_runner_id: { type: 'string' }
            }
        }
    },
    {
        name: 'rti_extract_continuation',
        description: 'Extract exact final rendered PNG frame and trailing 0.25s 32 kHz stereo audio WAV from a completed take for seamless shot-to-shot continuation.',
        inputSchema: {
            type: 'object',
            required: ['take_id'],
            properties: {
                take_id: { type: 'string' },
                tail_audio_sec: { type: 'number' }
            }
        }
    },
    {
        name: 'rti_cancel_job',
        description: 'Cancel a queued or running generation job or take.',
        inputSchema: {
            type: 'object',
            required: ['id'],
            properties: { id: { type: 'string' } }
        }
    },
    {
        name: 'rti_generate_timeline',
        description: 'Generate an ordered interactive timeline from an ordered list of take IDs or asset filenames.',
        inputSchema: {
            type: 'object',
            required: ['take_ids'],
            properties: {
                take_ids: { type: 'array', items: { type: 'string' } },
                title: { type: 'string' },
                transition: { type: 'string', enum: ['cut', 'crossfade'] },
                crossfade_duration_sec: { type: 'number' }
            }
        }
    },
    {
        name: 'rti_prepare_webrtc_upload',
        description: 'Negotiate a zero-server-bandwidth WebRTC P2P DataChannel asset upload to one or more online GPU runners. Returns signaling metadata and exact DataChannel handshake parameters — NEVER transfers file bytes through the MCP server.',
        inputSchema: {
            type: 'object',
            required: ['asset_id'],
            properties: {
                asset_id: {
                    type: 'string',
                    description: 'Target filename inside the runner enclave (filename-only, e.g. "ref_hero.png" or "voice_ref.wav")'
                },
                runner_id: {
                    type: 'string',
                    description: 'Optional specific online runner ID (defaults to all online runners if omitted and all_runners is true, or the first online runner)'
                },
                runner_ids: {
                    type: 'array',
                    items: { type: 'string' },
                    description: 'Optional list of runner IDs to stage the same reference asset across multiple GPUs via P2P WebRTC'
                },
                all_runners: {
                    type: 'boolean',
                    description: 'When true, include all online runners in the returned P2P WebRTC staging plan'
                },
                content_type: {
                    type: 'string',
                    description: 'Optional MIME type hint (e.g. "image/png", "audio/wav")'
                },
                normalize_audio_32k: {
                    type: 'boolean',
                    description: 'When true for audio uploads, instruct the runner to automatically normalize the uploaded clip to a clean 32 kHz stereo <= 15s PCM WAV inside its enclave right after SHA-256 verification.'
                }
            }
        }
    },
    {
        name: 'rti_inspect_take',
        description: 'Run closed-loop visual and audio QA on a completed take/asset: extracts a contact-sheet PNG grid (default 4x3 = 12 frames), an MP3 audio preview, exact ffprobe duration/dimensions, and optional tblend frame-difference motion score (motion_yavg). Runs locally on self-hosted server or as a runner-side job on Cloud MCP.',
        inputSchema: {
            type: 'object',
            properties: {
                take_id: { type: 'string', description: 'Completed take ID to inspect' },
                asset_id: { type: 'string', description: 'Direct asset filename (alternative to take_id)' },
                grid_cols: { type: 'integer', minimum: 2, maximum: 8, description: 'Contact sheet columns (default 4)' },
                grid_rows: { type: 'integer', minimum: 2, maximum: 6, description: 'Contact sheet rows (default 3)' },
                start_sec: {
                    type: 'number',
                    description: 'Optional window start time in seconds for dense frame-by-frame inspection (e.g. 3.4 to audit an impact glitch)'
                },
                end_sec: {
                    type: 'number',
                    description: 'Optional window end time in seconds for dense frame-by-frame inspection'
                },
                burn_timestamps: {
                    type: 'boolean',
                    description: 'Burn exact PTS timestamps onto each contact-sheet frame for surgical trim/splice auditing (default false)'
                },
                extract_audio: { type: 'boolean', description: 'Extract MP3 audio preview for vocal/SFX audit (default true)' },
                compute_motion: { type: 'boolean', description: 'Compute tblend frame-difference YAVG motion score (default true)' },
                runner_id: { type: 'string', description: 'Optional runner ID when dispatching runner-side QA inspection' }
            }
        }
    },
    {
        name: 'rti_render_widget',
        description: 'Render a self-contained HTML5 Generative UI widget (take-config, take-player, sequence-stitcher, or timeline).',
        inputSchema: {
            type: 'object',
            required: ['widget'],
            properties: {
                widget: { type: 'string', enum: ['take-config', 'take-player', 'sequence-stitcher', 'timeline'] },
                take_id: { type: 'string' },
                take_ids: { type: 'array', items: { type: 'string' } },
                title: { type: 'string' },
                default_prompt: { type: 'string' },
                first_frame_path: { type: 'string' }
            }
        }
    }
];
function checkSchemaType(value, expected, path) {
    if (expected === 'string' && typeof value !== 'string')
        return `${path} must be a string`;
    if (expected === 'boolean' && typeof value !== 'boolean')
        return `${path} must be a boolean`;
    if (expected === 'number' && (typeof value !== 'number' || !Number.isFinite(value))) {
        return `${path} must be a finite number`;
    }
    if (expected === 'integer' && (typeof value !== 'number' || !Number.isInteger(value))) {
        return `${path} must be an integer`;
    }
    if (expected === 'array' && !Array.isArray(value))
        return `${path} must be an array`;
    if (expected === 'object' && (typeof value !== 'object' || value === null || Array.isArray(value))) {
        return `${path} must be an object`;
    }
    return null;
}
/**
 * Lightweight schema validator driven by each tool's JSON Schema in `MCP_TOOLS`.
 */
export function validateToolArgs(schema, args) {
    const required = Array.isArray(schema.required) ? schema.required : [];
    for (const key of required) {
        const val = args[key];
        if (val === undefined || val === null || (typeof val === 'string' && !val.trim())) {
            return `Missing required argument '${key}'`;
        }
    }
    const properties = (schema.properties ?? {});
    for (const [key, propSchema] of Object.entries(properties)) {
        const val = args[key];
        if (val === undefined || val === null)
            continue;
        const typeErr = checkSchemaType(val, propSchema.type, key);
        if (typeErr)
            return typeErr;
        if (Array.isArray(propSchema.enum) && !propSchema.enum.includes(val)) {
            return `${key} must be one of: ${propSchema.enum.join(', ')}`;
        }
        if (typeof val === 'number') {
            if (typeof propSchema.minimum === 'number' && val < propSchema.minimum) {
                return `${key} must be >= ${propSchema.minimum}`;
            }
            if (typeof propSchema.maximum === 'number' && val > propSchema.maximum) {
                return `${key} must be <= ${propSchema.maximum}`;
            }
        }
        if (Array.isArray(val) && propSchema.items && typeof propSchema.items === 'object') {
            const itemSchema = propSchema.items;
            for (let i = 0; i < val.length; i += 1) {
                const itemErr = checkSchemaType(val[i], itemSchema.type, `${key}[${i}]`);
                if (itemErr)
                    return itemErr;
            }
        }
    }
    return null;
}
