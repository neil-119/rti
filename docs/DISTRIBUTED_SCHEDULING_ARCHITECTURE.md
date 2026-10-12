# RTI Distributed Multimodal Scheduling Architecture

## 1. Executive Summary

RTI Studio distributes generative AI workloads across a decentralized, user-owned pool of desktop runners. Users can connect **as many runners as they want**—there are zero runner limits or paywalls.

Workloads span four primary model categories / modalities:
- **Video Generation** (e.g. MiniMax-H3, Wan2.1, HunyuanVideo)
- **Image Generation** (e.g. Flux.1, SDXL, SD 3.5)
- **Audio & Speech** (e.g. Whisper, Bark, XTTS)
- **Text & Prompt Expansion** (e.g. Llama 3.1, Mistral)

Because loading tens of gigabytes of `.safetensors` model weights from disk into GPU VRAM requires noticeable time (5–45 seconds per swap), a naive FIFO job execution creates severe **VRAM thrashing**.

This architecture defines:
1. **Per-Runner Job Queues with Warm-First Grouping**: Runners group queued tasks and execute warm jobs first, only swapping models when necessary.
2. **Zero-Swap Ideal Compute State**: With sufficient combined pool compute, all required models remain hot in VRAM indefinitely.
3. **RTI Cloud Category Assignments**: The cloud coordinator assigns specific model categories/modalities to specific runners, configurable in the web dashboard.
4. **Zero-Cloud WebRTC Data Plane**: All media content, prompts, and tensors stream strictly peer-to-peer over WebRTC.

---

## 2. Zero-Cloud WebRTC Data Plane

To ensure RTI remains 100% free and open-source without incurring cloud bandwidth or relay costs:
- **Cloud Control Plane**: Relays lightweight JSON metadata only (runner registrations, heartbeats, model catalog indices, category assignments, and STUN signaling). Zero image, video, audio, or tensor bytes ever touch RTI cloud servers.
- **WebRTC Data Plane**: 
  - Direct P2P connection between user client and designated runner using free STUN (`stun:stun.cloudflare.com:3478` and `stun:stun.l.google.com:19302`).
  - Inputs (prompts, initialization frames, reference audio) and outputs (progress tokens, latent stream previews, final safetensors/mp4/wav files) travel exclusively over encrypted WebRTC DataChannels.

```
       +--------------------------------------------+
       |             RTI Cloud Signaling            |
       |  (Metadata only: < 2 KB per orchestration) |
       +---------------------+----------------------+
                             |
         +-------------------+-------------------+
         | SDP Offer / Answer                    | SDP Offer / Answer
         v                                       v
+------------------+     Direct WebRTC P2P     +-------------------+
|  Browser Client  | <=======================> | Desktop Runner 1  |
|  (User Studio)   |       (DataChannel)       | (Assigned: Video) |
+------------------+                           +-------------------+
         ^                                               |
         |               Direct WebRTC P2P               |
         +=============================================> | Desktop Runner 2  |
                         (DataChannel)                   | (Assigned: Image) |
                                                         +-------------------+
```

---

## 3. Per-Runner Local Job Queue & Warm-First Execution

Each runner maintains its own internal **Job Queue**. The complete job execution engine will be implemented in subsequent phases, following this scheduling model:

### 3.1 Job Grouping
When jobs arrive at a runner over WebRTC, the runner organizes its queue by **Target Model / Modality**:

$$\text{Queue} = \{ J_{\text{model}_1, 1}, J_{\text{model}_1, 2}, J_{\text{model}_2, 1}, J_{\text{model}_3, 1}, \dots \}$$

### 3.2 Warm-First Processing Algorithm
1. **Drain Warm Jobs First**: The runner checks which models are currently loaded ("warm") in GPU VRAM. It immediately processes all jobs belonging to those warm models without performing any model load or unload operations.
2. **Batch Model Transition**: Once the queue has no more jobs for the currently resident models:
   - The runner selects the next model group having the largest pending job backlog or highest priority.
   - It cleanly unloads the previous model weights from VRAM.
   - It memory-maps and loads the new model weights from local NVMe `.safetensors` files.
   - It processes that entire group of jobs sequentially to maximize the return on the swap cost.
3. **Repeat**: The cycle continues until the local queue is empty.

```
Incoming Jobs: [Job(Video), Job(Audio), Job(Video), Job(Text), Job(Video)]
Currently Warm in VRAM: [Video Model]

Step 1: Execute all Warm Jobs -> Job(Video #1), Job(Video #2), Job(Video #3)  (0s Swap Overhead)
Step 2: Unload Video Model -> Load Audio Model
Step 3: Execute Group -> Job(Audio)
Step 4: Unload Audio Model -> Load Text Model
Step 5: Execute Group -> Job(Text)
```

---

## 4. The Zero-Swap Ideal Compute State

The ultimate design goal of RTI's distributed architecture is to achieve **Zero-Swap Operation**:

- Users can connect as many desktop runners to their workspace pool as they wish (e.g., home workstation, rendering rig, studio machine, office PC).
- When total pool compute and VRAM across all active runners is sufficient to accommodate the active model library, **models remain resident in VRAM permanently**.
- In this ideal state:
  - Runner A keeps Video resident (e.g. MiniMax-H3).
  - Runner B keeps Image generation resident (e.g. Flux.1).
  - Runner C keeps Audio & Speech resident (e.g. Whisper + XTTS).
  - Runner D keeps LLM / Prompt expansion resident (e.g. Llama 3.1).
- Swapping is completely eliminated, enabling instantaneous generation across all modalities.

---

## 5. RTI Cloud Category Assignment & Dashboard Configuration

The RTI cloud coordinator manages high-level routing metadata by dividing and conquering model modalities across available runners:

### 5.1 Category Assignment
- The cloud coordinator classifies models into distinct categories:
  - **Category: Video**
  - **Category: Image**
  - **Category: Audio / Speech**
  - **Category: Text / LLM**
- Runners report their detected hardware specs (GPU model, VRAM capacity, CPU, RAM) during registration.
- The cloud automatically matches and assigns model categories to runners that have appropriate VRAM headroom.

### 5.2 Web Dashboard Configuration (Planned Feature)
In an upcoming update, the RTI Web Dashboard will provide an intuitive configuration interface for pool management:
- **Runner Category Toggles**: Assign specific categories or models to specific runners (e.g. pin "Video" exclusively to a 32 GB RTX 5090 runner, pin "Image" to an RTX 4080 runner).
- **Custom Modality Rules**: Configure fallback priorities when a runner goes offline.
- **VRAM Reservation Sliders**: Reserve VRAM headroom for UI responsiveness or batch sizing.

---

## 6. Auto Mode Heuristics (Hardware-Aware)

Runners offer two automated `.safetensors` quantization selection presets:

### Strategy 1: Prioritize Parallelism
- **Objective**: Maximize simultaneous resident models with zero swap overhead.
- **Selection**: Picks efficient quants (FP8-scaled, W6A8, INT8-ConvRot) designed to fit multiple modalities simultaneously into the runner's VRAM.

### Strategy 2: Prioritize Quality
- **Objective**: Maximum visual/audio fidelity and parameter precision.
- **Selection**: Picks the highest precision quantization (BF16, INT8) that fits in available VRAM, accepting that model grouping and swaps will take place when alternating between modalities.

---

## 7. Strict Safetensors Policy

In accordance with RTI security rules in `AGENTS.md`:
- **Format**: All models, checkpoints, LoRAs, and VAEs **MUST** strictly use the `.safetensors` file format.
- Unsafe pickle-based formats (`.ckpt`, `.pt`, `.bin`, `.pth`) are strictly prohibited due to arbitrary code execution risks.
