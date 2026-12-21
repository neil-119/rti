# Example: *THE LAST ORBIT* (Black Hole Short Film)

![THE LAST ORBIT Hero Frame](hero_black_hole.jpg)

This folder contains the **16-shot, ~2m23s AI sci-fi short film** (*THE LAST ORBIT*) directed, generated, scored, upscaled to 4K, and stitched **100% locally on GPU hardware through RTI's MCP server** — zero cloud video APIs, zero Python, strictly `.safetensors` weights.

- **Watch the film:** [`the_last_orbit.mp4`](the_last_orbit.mp4) *(720p web preview encoded from the 3840×2160 4K SeedVR2 master)*
- **Visual overview:** [`storyboard_grid.jpg`](storyboard_grid.jpg)

![THE LAST ORBIT 9-Frame Storyboard](storyboard_grid.jpg)

---

## How We Made It (Step-by-Step Pipeline)

Every step below was invoked by an AI agent talking directly to RTI's MCP tools:

### 1. Lock Continuity First (`rti_upsert_profile`)
Before generating a single frame of video, we created a **Continuity Profile** defining:
- **Protagonist:** Elias Vance (`409-V`), wearing a weathered burnt-orange cylindrical-pod pressure jumpsuit with twin metal harness buckles.
- **Set Bible:** Dark riveted cylindrical orbital observation pod with a single circular reinforced porthole facing an accreting golden-orange black hole.
- **Audio Policy (`diegetic_only`):** Every video clip generates only realistic diegetic sound (breathing, metal creaks, harness clicks, spoken dialogue) with `non_diegetic_music: N/A` so the orchestral score can be mixed cleanly later.

### 2. Generate & Edit Keyframes (`rti_generate_image` / `rti_edit_image`)
We anchored key moments using **SenseNova-U1.6-8B-MoT** (`sensenova-u1.6-int8-convrot.safetensors` + 8-step `.safetensors` LoRA) so Elias's suit, face, and pod interior stayed consistent across acts.

| Original `rti_generate_image` (19s) | Edited with `rti_edit_image` (5s) |
| :---: | :---: |
| ![SenseNova T2I](sensenova_gen.jpg) | ![SenseNova Edit](sensenova_edit.jpg) |

### 3. Generate 16 Synchronized Video + Audio Shots (`rti_generate_take`)
Each 5–10 second shot was generated on DGX Spark GPUs using **`pi-H3` (`minimax-h3`)** with synchronized 24 fps video + 32 kHz stereo audio:

| Act | Shots | Story Beats & Key Prompts |
| :--- | :---: | :--- |
| **Prologue & Act I: Awakening** | `#01 – #05` | Exterior pod release into deep space (`#01`) → Elias wakes strapped to the bench, sees the golden accretion disk through the porthole, and whispers *"What is that?"* (`#02`) → Unbuckles the `409-V` twin-buckle harness in zero-G and drifts toward the viewport (`#03`) → Deep-space exterior pan from the riveted pod across the starfield to the menacing black hole (`#04`) → Drifts in disbelief against the bare riveted walls (`#05`). |
| **Act II: Denial & Drift** | `#06 – #10` | Exterior pod drift in silent vacuum (`#06`), 3/4 floating profile (`#07`), bulkhead pounding (`#08`), weightless zero-G tumble (`#09`), and exterior scale against the growing black hole (`#10`). |
| **Act III: Memory & Acceptance** | `#11 – #13` | Memory of home (`#11`), curled zero-G drift (`#12`), and quiet acceptance as the photon-sphere glow fills the cabin (`#13`). |
| **Act IV: Horizon Plunge & Title** | `#14 – #16` | Fiery exterior plunge into the accretion disk (`#14`), event horizon crossing (`#15`), and *THE LAST ORBIT* title card (`#16`). |

### 4. Score the Film (`rti_generate_music`)
We composed the three-act 48 kHz stereo orchestral score locally using **[ACE Music V1 Flash](https://acemusic.ai)** (`ace-music-v1-flash.safetensors` — pure-Rust Looped Qwen3.5-2B LM + Bidirectional FlowText2Music DiT + `EAR_VAE2` SpecDecoder + 4096-pt iSTFT; **ACE-Step 1.5** also remains available as an option):
- **Act I (Somber Opening):** slow weeping solo cello, quiet melancholic low strings, and sparse hollow piano.
- **Act II (Escalating Fear & Franticness):** accelerating staccato violin ostinatos, rising dissonant French horns, and pounding frantic percussion as the pod falls closer to the black hole.
- **Act III–IV (Eerie, Alien, Dark Finale):** unsettling bowed string harmonics, abyssal sub-bass drones, cold metallic shimmer, and dark atmospheric dissonance through the event horizon.

### 5. Upscale All 16 Clips with Rock-Steady Temporal Consistency (`rti_upscale_take`)
All 16 clips were restored in parallel across two DGX Sparks using our pure-Rust + custom CUDA **SeedVR2** engine with:
```json
{
  "model_id": "seedvr2-3b-int8-convrot.safetensors",
  "target_resolution": 1080,
  "aspect_ratio": "16:9",
  "batch_size": 49,
  "temporal_overlap": 9,
  "tile_size": 1024,
  "color_fix": "wavelet",
  "steps": 1
}
```
Our **causal temporal VAE slicing** keeps VAE VRAM flat even at `batch_size = 49`, eliminating frame-to-frame skin shimmer on faces and keeping hull rivets razor-sharp.

### 6. Stitch, Duck Audio & Master to 4K (`rti_stitch_takes`)
Finally, `rti_stitch_takes` assembled all 16 upscaled clips with exact trim points, `cut` / `crossfade` transitions, automatic dialogue ducking (`score_volume_db: -5.5`, `ducking: true`), and conformed the master to `3840×2160` 16:9 4K.
