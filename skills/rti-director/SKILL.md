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
   - Multi-take assembly is handled by the interactive **`SequenceStitcherWidget`** (`/widgets/sequence-stitcher`) and the **`rti_stitch_takes`** MCP tool (`POST /takes/stitch`).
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
| `rti_generate_take` | Queue a video/audio or keyframe take on the local GPU runner. Accepts `prompt`, `aspect_ratio` (`16:9`, `9:16`, `1:1`, `2.39:1`), `camera_movement` (`static`, `pan_right`, `pan_left`, `zoom_in`, `tracking`), reference assets, and continuation frame. Returns `take`, `job`, and widget URLs. |
| `rti_get_job_status` | Poll live progress (`progress`, `stage`, `step`/`total_steps`, `chunk`/`total_chunks`, `eta_seconds`) and output `asset_url`. |
| `rti_list_takes` | List generated and in-progress takes in the flat media library. |
| `rti_get_asset` | Resolve the HTTP streaming URL (`/assets/:asset_id`) and local file path for any take or asset. |
| `rti_stitch_takes` | Concatenate or crossfade an ordered list of `take_ids` or `clips` with per-clip `trim_start` and `trim_end` handles into a single master MP4 via FFmpeg. |
| `rti_cancel_job` | Cancel a queued or running take/job. |
| `rti_render_widget` | Render self-contained HTML5 Generative UI widgets (`take-config`, `take-player`, `sequence-stitcher`). |

---

## 3. Automatic Prompt Structuring Rules (MiniMax H3 Video+Audio)

Users should never have to manually tune latent window counts or frame indices. When calling `rti_generate_take`, structure prompts automatically:

1. **Multi-Beat Narrative Prompts (`Act 1 -> Act 2 -> Act 3`)**:
   - When a shot contains sequential actions (e.g. a character speaks, throws an object, and a creature emerges), structure the prompt with `->` separators so the runner's `build_phase_prompt` assigns one distinct latent window per narrative act:
     - **Act 1 (Setup / Speaking)**: Specify medium waist-up framing, clear lip-sync speech, and the initial action.
     - **Act 2 (Action Climax)**: Specify close-up hero focus on the mid-air object/burst.
     - **Act 3 (Payoff / Reveal)**: Specify close-up hero portrait of the revealed character with expressive audio cues.
2. **Positive Visual Directives Only**:
   - Diffusion text encoders attend strongly to nouns even when preceded by `"no"` or `"without"`. Always phrase camera framing positively (e.g., `"tight close-up foreground focus, soft bokeh background"` instead of `"no distant tiny figures"`).
3. **Global Audio & Pacing Defaults**:
   - The runner automatically applies `20ms` sliding-window RMS silence detection on reference speech WAVs, discrete 3:2 anime cel cadence (zero ghosting), and per-window scene-synchronized audio assembly with a settled final pose hold so character cries/dialogue never get cut off early.

---

## 4. Interactive Generative UI Widget Workflow

- **Configure a Shot (`take-config`)**: `http://localhost:8081/widgets/take-config`
- **Preview a Take (`take-player`)**: `http://localhost:8081/widgets/take-player?take_id=<TAKE_ID>`
- **Stitch Multiple Takes (`sequence-stitcher`)**: `http://localhost:8081/widgets/sequence-stitcher`
  - Allows the user to check/uncheck takes, reorder clips (`↑` / `↓`), choose Clean Cut or Smooth Crossfade, preview clips inline, and click **Render Final Stitched MP4**.
