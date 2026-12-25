# Example: *Ossuary Skeleton Legion* (Original 2D Dark-Fantasy Anime Action)

![Ossuary Skeleton Legion Hero Frame](hero_ossuary_legion.jpg)

This folder contains a **15-second, 100% original-IP 2D anime action sequence** (*Ossuary Skeleton Legion*) directed, generated, scored, face-fixed, upscaled to 4K, and stitched **100% locally on GPU hardware through RTI** — zero cloud video APIs, zero Python, strictly `.safetensors` weights.

- **Watch the sequence:** [`ossuary_skeleton_legion.mp4`](ossuary_skeleton_legion.mp4) *(720p web preview encoded from the 3840×2160 4K SPAN master)*
- **Visual overview:** [`storyboard_grid.jpg`](storyboard_grid.jpg)

![Ossuary Skeleton Legion 9-Frame Storyboard](storyboard_grid.jpg)

---

## How We Made It (Step-by-Step Pipeline)

### 1. Original Character & Environment Reference Plates
We created 100% original character bust sheets and environment anchors to lock design consistency across all shots:
- **Kael (Protagonist):** Lean silver-haired necromancer with tousled white hair, glowing emerald-green eyes, and a black high-collared trench coat with crimson inner lining.
- **Vex (Rival):** Sharp-featured crimson-clad duelist slammed into the ossuary stone floor.
- **Sunken Ossuary & Skeleton Legion:** Vast gothic cathedral hall with glowing emerald necromantic fire, hundreds of skeleton warriors, and three towering horned Lich-Commanders.

### 2. Chained 20-Step Base Ref2VA + Stepped `H3-ANIME-LORA` (`rti_generate_take`)
Three chained shots (`1280×704`, 24 fps, Base `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, `res_multistep`, `shift_v = 12.0`, `shift_a = 3.0`, stepped `h3_anime_lora.safetensors` at `0.50` for early motion steps `0..10` and `0.30` for late detail steps `10..20`) with last-frame-to-first-frame visual chaining:
1. **Shot 1 (`0:00 – 0:05`):** Emerald aerial slam impact into the gothic stone floor, shattering rubble as Kael lands crouched at the crater rim.
2. **Shot 2 (`0:05 – 0:10`):** High-speed emerald dash across the vaulted ossuary hall; Kael halts in the center and raises his hand to ignite emerald fissures across the floor.
3. **Shot 3 (`0:10 – 0:15`):** Hundreds of skeletal warriors and three horned Lich-Commanders erupt from emerald pillars of fire to fill the cathedral.

### 3. Dark Orchestral Score (`rti_generate_music`)
A 20-second, 48 kHz stereo dark gothic orchestral battle score generated locally with **[ACE Music V1 Flash](https://acemusic.ai)** (`ace-music-v1-flash.safetensors`) and mixed cleanly underneath the diegetic impact/fire sound effects.

### 4. Distant-Face Restoration (`rti_face_fix`)
Because wide anime action shots allocate relatively few 16×16 DiT tokens to distant faces, we ran a 2-pass **pure-Rust H3 Face Fix** (`512×512` linearly tracked crop, Base Ref2VA partial-noise V2V at `denoise = 0.42`, `steps = 10`, `shift_v = 12.0`, `h3_anime_lora @ 0.35`, cosine-feathered elliptical composite) on:
- **Pass 1 (`2.6s – 5.0s`):** Kael crouched at the smoking crater rim.
- **Pass 2 (`7.2s – 9.6s`):** Kael raising his arm in the center of the hall during the summoning.

### 5. 2D Anime 4K Upscaling (`rti_upscale_take` — Pure-Rust SPAN)
Upscaled to `3840×2160` 4K using our pure-Rust **SPAN** engine (`2x_ModernSpanimationV1.safetensors`, ~1.3s/frame on DGX Spark) — preserving crisp 2D anime cel shading and sharp lineart without introducing photorealistic eye distortion.
