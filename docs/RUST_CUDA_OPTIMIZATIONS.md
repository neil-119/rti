# Beyond Python: Pure-Rust & Custom CUDA Optimizations in RTI

> **Zero Python. Zero `cuDNN`. Zero `pickle`. Strictly `.safetensors`-only.**
>
> RTI (*Real-Time Inference*) replaces sprawling Python/PyTorch/ComfyUI inference stacks with a single statically compiled Rust binary (`rti-runner`) powered by **Candle**, **hand-written CUDA PTX kernels**, **direct `cuBLAS` Tensor Core GEMMs**, and **load-time algebraic weight fusion**—running multimodal video+audio (`MiniMax-H3` / `pi-H3`), 4K video super-resolution (`SeedVR2`), 4K image generation & multi-reference editing (`SenseNova-U1.6-8B-MoT`), 48 kHz stereo music (`ACE-Step 1.5`), and zero-shot speech (`Ming 3.0 TTS`) across both 24–32 GB discrete GPUs (RTX 4090 / 5090) and 128 GB unified-memory Grace-Blackwell nodes (NVIDIA DGX Spark `GB10`).

---

## 1. Executive Summary of Measured Gains

| Subsystem | Original Python / Naive Baseline | RTI Pure-Rust + Custom CUDA Implementation | Measured Impact |
| :--- | :--- | :--- | :--- |
| **SeedVR2 3D Causal VAE Encoder** (`1920×1088×9`, GB10) | `11.35 s` (`NCTHW`, generic `im2col`, uncoalesced GN) | `1.56 s` (Zero-cuDNN `NTHWC` L2-resident 3D-fused Winograd + warp-coalesced GN) | **7.3× faster** |
| **SeedVR2 3D Causal VAE Decoder** (`1920×1088×9`, GB10) | `13.85 s` (`NCTHW`, separate upsample & pixel-shuffle) | `4.38 s` (`NTHWC` L2-chunked Winograd + fused `Upsample3D` pixel-shuffle + fused residual) | **3.2× faster** |
| **SeedVR2 `GroupNorm3D + SiLU`** (`544×544×9`, C=256) | `64.5 ms` (`70 GB/s`, strided channel loops) | `20.6 ms` (**`220.4 GB/s`** — 100.7% of GB10 peak D2D bandwidth, FP64 stats) | **3.1× faster** |
| **SeedVR2 Wavelet Color Fix** (`1920×1088×9`) | `~20.0 s` (per-pixel tensor ops / single-threaded) | `0.26 s` (Multi-threaded unrolled 5-tap separable wavelet in pure Rust) | **77× faster** |
| **SeedVR2 End-to-End 1080p→4K Pipeline** (GB10) | `11.4 s / frame` (tiled `768×768` with seams) | `3.62 s / frame` (seamless **1-tile `1920×1088×9`** via chunked-Q `MidAttention3D`) | **3.15× faster**, zero seams |
| **INT8 ConvRot + LoRA Linear Projections** (`MiniMax-H3`, `SenseNova-U1.6`) | Per-step online Walsh-Hadamard + FP32 dequant + transpose + separate LoRA GEMMs | Adaptive dual-mode: **load-time algebraic unrotation + LoRA fusion** on ≥48–64 GB GPUs; **1-byte `U8` + parallel LoRA residual** on 24–32 GB GPUs | **Zero runtime Hadamard/LoRA overhead** on Spark; **50% VRAM** (`18 GB`) on 24 GB GPUs |
| **MiniMax-H3 Video + Audio Pipeline** (`pi-H3` DWD + MovieRoll) | 20-step diffusion + 36-layer 3D Video VAE + lossy H.264 re-encode chaining | 2/4-step `SolH3DWDHead` (no Video VAE) + **zero-roundtrip `.safetensors` latent tail** + HieraKV compaction + MultiDiffusion | **~10× faster** per clip, drift-free long-horizon chaining |

---

## 2. Architecture Overview: Why Pure Rust + Custom PTX Beats Python Stacks

Original open-weight model repositories ship separate Python runtimes with heavy dependency trees (`PyTorch`, `cuDNN`, `xFormers`, `triton`, `comfy-kitchen`, `accelerate`, `diffusers`, `transformers`). Beyond startup latency, Python GIL overhead, and `.pt`/`.ckpt` pickle security risks, those runtimes leave massive performance on the table on modern unified-memory accelerators like **NVIDIA DGX Spark (`GB10`, `cc=12.1`, 48 SMs, 24 MB L2, 91.8 TFLOPS BF16, 218.9 GB/s DRAM)**.

On `GB10`, the compute-to-bandwidth ridge point is **~419 FLOPs/byte**. Any operator that writes unnecessary intermediate tensors to DRAM—such as `im2col` expansion, layout transposes, separate `GroupNorm` + `SiLU` passes, separate `Upsample3D` bias + 3D pixel-shuffle buffers, or per-step online Hadamard rotations—instantly hits the 219 GB/s memory wall.

```mermaid
flowchart LR
    ST[".safetensors Weights Only (Zero Pickle)"] --> MMAP["Zero-Copy memmap2 Loader"]
    MMAP --> OPT{"HardwareOptProfile (VRAM / Unified Mem)"}
    OPT -->|">= 48-64 GB (DGX Spark GB10)"| FUSE["Load-Time Algebraic Fusion (Dequant + H256^-1 + LoRA + Pre-Transpose)"]
    OPT -->|"24-32 GB (RTX 4090 / 5090)"| COMPACT["Compact 1-Byte U8 GPU Storage + Parallel Low-Rank LoRA Residual"]
    FUSE --> ENGINE["Pure-Rust Candle + Custom CUDA PTX + cuBLAS Engine"]
    COMPACT --> ENGINE
    ENGINE --> V1["SeedVR2 4K Upscaler (NTHWC L2-Winograd VAE)"]
    ENGINE --> V2["SenseNova-U1.6 4K Image Gen & Edit (MoT Prefix KV Cache)"]
    ENGINE --> V3["MiniMax-H3 / pi-H3 Video+Audio (DWD + MovieRoll HieraKV)"]
    ENGINE --> V4["ACE-Step 1.5 Music & Ming 3.0 TTS (Weight-Norm Fused Oobleck)"]
```

---

## 3. Deep Dive #1: Zero-cuDNN Custom CUDA PTX Engine for 3D Causal Video VAEs (`SeedVR2`)

**Source files:**
- [`seedvr2_vae.cu`](file:///c:/repos/rti/runner/src-tauri/src/inference/kernels/seedvr2_vae.cu) — 718 lines of hand-tuned CUDA C++ compiled via `nvcc --ptx -O3 -arch=compute_80` in [`build.rs`](file:///c:/repos/rti/runner/src-tauri/build.rs) and embedded directly into the Rust binary via `include_str!`.
- [`seedvr2_cuda.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/seedvr2_cuda.rs) — 943 lines of safe Rust bindings over `cudarc` and raw `cublasGemmStridedBatchedEx` (BF16 Tensor Core, FP32 accumulate).
- [`seedvr2_vae.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/seedvr2_vae.rs) & [`seedvr2_pipeline.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/seedvr2_pipeline.rs) — End-to-end `NTHWC` pipeline, chunked-Q `MidAttention3D`, and multi-threaded Wavelet color fix.

In PyTorch/ComfyUI, `CausalConv3d` relies on `cuDNN` heuristics over `NCTHW` (`[B, C, T, H, W]`) tensors, allocating large causal temporal padding copies before every 3D convolution. In pure-Rust Candle (which has no `cuDNN` 3D convolution backend), naive 3D `im2col` blew up memory traffic and made VAE encode + decode take **25.2 seconds** per 9-frame 1080p chunk. We replaced the entire VAE hot path with a **zero-cuDNN, end-to-end channel-last `NTHWC` (`[B, T, H, W, C]`, BF16) CUDA PTX + cuBLAS engine**.

### 3.1 L2-Resident 1D-Chunked 3D-Fused Winograd `F(2×2, 3×3)` `CausalConv3d`

Every spatial `3×3` slice inside a `3×3×3` causal 3D convolution is converted into **Winograd `F(2×2, 3×3)`** (`4×4` tile transforms, reducing arithmetic by **2.25×** over direct `3×3` `im2col`). We discovered two hardware-level insights through direct GB10 microbenchmarking:

1. **Why 3D-Fused `beta=0` Beat Temporal-Reuse `beta=1` by 1.5×:**
   Intuitively, caching spatial Winograd transforms across frames `t-2, t-1, t` and accumulating into output buffer `M` with `beta=1` saves input-transform FLOPs. On GB10, however, `beta=1` forced **3× DRAM read-modify-write passes** on `M` (`427 ms` vs `285 ms` on a `544×544`, `512→512` layer!). Instead, our 3D-fused transform packs all 3 causal temporal taps `(t-2, t-1, t)` into a single `K = 3 · C_in` dimension and executes **one single `beta=0` `cublasGemmStridedBatchedEx` (`batch=16`)** with zero read-modify-write traffic.
2. **1D Tile Chunking Inside GB10's 24 MB L2 Cache (`V + M <= 18 MB`):**
   At full `1920×1088` resolution, full-frame Winograd transform buffers `V` (`[16, P, 3·C_in]`) and `M` (`[16, P, C_out]`) exceed GB10's 24 MB L2 cache and spill to 219 GB/s DRAM. By dynamically partitioning the flattened spatial tile grid `P = ceil(H/2) · ceil(W/2)` into 1D tile chunks sized so `bytes(V_chunk) + bytes(M_chunk) <= 18 MB`, the input transform writes `V` straight into L2, `cuBLAS` consumes `V` from L2 and writes `M` into L2, and the fused output transform consumes `M` from L2—**turning a DRAM-bound convolution into an L2-resident Tensor Core pipeline**.
3. **Zero-Padding Frame-0 Causal Filter Folding (`U_sum`):**
   SeedVR2's causal 3D convolution replicates frame `t=0` twice (`[x_0, x_0, x_0]` for `t=0`, `[x_0, x_0, x_1]` for `t=1`). Rather than allocating a padded `[T+2, H, W, C]` tensor at runtime, we pre-transform two compact filter banks at load time:
   - $U_{\text{full}}$ (`[16, 3·C_in, C_out]`) for general causal frames `t >= 1` (with tap clamping `max(0, t - dt)` inside the input-transform kernel—zero memory copies!).
   - $U_{\text{sum}} = \sum_{k_t=0}^{2} G W_{k_t} G^T$ (`[16, C_in, C_out]`) for frame `t = 0`, cutting frame-0 GEMM work by **3×** with zero padding overhead.
4. **Fused Output Transform + Bias + Residual Skip Connection:**
   Our Winograd output kernel `winograd_out_2x2_nthwc_bf16` fuses `A^T M A + bias + residual` in registers before a single coalesced `NTHWC` BF16 writeback, completely eliminating standalone residual-addition memory sweeps.

### 3.2 Coalesced 1-Warp-Per-Pixel FP64-Accumulated `GroupNorm3D + Fused SiLU` (`220.4 GB/s`)

SeedVR2's VAE uses `num_groups = 32` per-frame GroupNorm followed immediately by `SiLU`.
- Our first `NTHWC` kernel iterated groups with strided channel reads and hit only **`70 GB/s` (`64.5 ms`)**.
- By reorganizing the thread block so **one warp (`threadIdx.x = g ∈ 0..31`) processes all 32 groups of the same pixel simultaneously**, every warp issues 100% contiguous, sector-aligned `uint2` (`64-bit` for `C=128`) or `uint4` (`128-bit` for `C=256/512`) `__ldg` transactions across adjacent channels!
- Reductions accumulate in **IEEE-754 FP64 registers** + `atomicAdd(double*)` so variance across `1920×1088` (~2.1M pixels) has zero catastrophic cancellation—and pass 2 fuses affine `(x - μ) · inv_std · γ + β` directly with `SiLU(y) = y / (1 + exp(-y))`.
- **Measured result on GB10:** `20.6 ms` at **`220.4 GB/s`** — literally saturating 100% of measured hardware DRAM bandwidth!

### 3.3 Fused `Upsample3D` Bias + Coalesced 3D Pixel-Shuffle + `remove_head(1)`

In the original Python SeedVR2 VAE, `Upsample3D` runs a `1×1×1` pointwise convolution expanding channels by `8×` (`C → 8C`), adds bias, reshapes `[B, 8C, T, H, W]`, permutes to `[B, C, 2T, 2H, 2W]`, and slices off frame `0` (`remove_head`). At `1920×1088×9`, that intermediate tensor alone moves **~12 GB of DRAM traffic per upsample stage**.

In [`seedvr2_vae.cu`](file:///c:/repos/rti/runner/src-tauri/src/inference/kernels/seedvr2_vae.cu), `upsample3d_pixel_shuffle_nthwc_bf16` fuses the `8C` bias addition, the `(2, 2, 2)` spatio-temporal pixel-shuffle permutation, and `remove_head(times=1)` into a single coalesced pass—eliminating the entire intermediate tensor and layout transpose.

### 3.4 Chunked-Q `MidAttention3D` & Multi-Threaded 5-Tap Wavelet Color Fix

- **Seamless Single-Tile `1920×1088` Restoration:** In the VAE bottleneck (`H/8 × W/8 = 240 × 136 = 32,640` spatial tokens per frame), standard `Q @ K^T` materializes a `32640 × 32640` attention matrix (`~4.3 GB` per frame in FP32, causing OOM on 24–32 GB GPUs and forcing `768×768` tiling with subtle tile boundaries). Chunking `MidAttention3D` along the query axis (`MID_ATTN_Q_CHUNK = 2048`) caps peak attention scratch to `< 260 MB`, unlocking **seamless 1-tile `1920×1088×9`** on DGX Spark!
- **77× Faster Pure-Rust Wavelet Color Fix:** Replaced per-pixel tensor wavelet decomposition (`~20 s` per 9-frame 1080p chunk) with a zero-allocation, unrolled 5-tap separable binomial wavelet filter parallelized across frames via `std::thread::scope` (`0.26 s` per 9-frame chunk).

---

## 4. Deep Dive #2: Load-Time Algebraic ConvRot Unrotation & LoRA Fusion

**Source files:**
- [`hadamard.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/hadamard.rs) — Walsh-Hadamard `H_256` construction (`comfy-kitchen` Apache-2.0 parity).
- [`minimax_dit.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/minimax_dit.rs) (`HardwareOptProfile`, `Int8Linear::load_fused_unrotated`).
- [`sensenova_mot.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/sensenova_mot.rs) (`MotLinear::load`, `test_convrot_fused_unrotation_matches_compact_u8_with_lora`).

Modern INT8 ConvRot checkpoints (`MiniMax-H3`, `pi-H3`, `SeedVR2`, `SenseNova-U1.6-INT8-ConvRot-W8A8`) suppress activation outliers by rotating input activations with a normalized block-diagonal Walsh-Hadamard matrix $H_{256}$ (`group_size = 256`) and storing pre-rotated signed `INT8` weights $W_{\text{int8}}$ with per-output-channel FP32 scales $s$:

$$y_{\text{base}} = (x H_{256}) \, (W_{\text{int8}} \odot s)^T$$

When a distilled LoRA adapter (`pi-H3` 2/4-step DWD, or `SenseNova-U1.6` 4/8-step LoRA) is attached, naive Python/ComfyUI runtimes run **four separate operations per linear layer on every denoising step**:
1. Online Hadamard activation rotation `x_rot = x @ H_256`
2. Weight dequantization & transpose
3. Base GEMM `x_rot @ W_q^T * s`
4. Two extra LoRA GEMMs `(x @ A^T) @ B^T * (α/r)`

### RTI's Dual-Mode Algebraic Breakthrough

Because the normalized regular Walsh-Hadamard matrix $H_{256}$ is **symmetric and orthogonal** ($H_{256} = H_{256}^T$ and $H_{256}^2 = I$), the entire pipeline simplifies algebraically:

$$(x H_{256})(W_{\text{int8}} \odot s)^T + \frac{\alpha \cdot \gamma}{r} (x A^T) B^T \;=\; x \Bigl( (W_{\text{int8}} \odot s) H_{256} + \frac{\alpha \cdot \gamma}{r} (B A) \Bigr)^T$$

RTI automatically detects available GPU/unified memory (`HardwareOptProfile` / `RTI_SENSENOVA_FUSE_BF16`) and chooses the optimal strategy per machine:

1. **High-VRAM / Unified-Memory Mode (`>= 48–64 GB`, e.g., 128 GB DGX Spark):**
   - At load time, decodes `U8` two's-complement INT8 weights directly on GPU, multiplies by `weight_scale`, applies inverse Hadamard `H_256` in FP32, adds `lora_scale * (B @ A)` in FP32, casts to BF16, and pre-transposes to contiguous `[in, out]`.
   - At inference time, **every one of the 588 quantized projections in SenseNova-U1.6 and every block projection in MiniMax-H3 executes as ONE single contiguous BF16 Tensor Core GEMM**—zero Hadamard GEMMs, zero casts, zero transposes, zero LoRA overhead!
2. **Compact 24–32 GB GPU Mode (RTX 4090 / 5090):**
   - Stores weights on GPU as **raw 1-byte `U8`** (`18.0 GB` for SenseNova-U1.6, `19.5 GB` for MiniMax-H3 — zero BF16 bloat!).
   - Decodes signed two's-complement on GPU via branchless `where_cond(w_u8 >= 128, w - 256, w)`.
   - Evaluates the low-rank LoRA branch `((x @ A^T) @ B^T) * scale` in parallel in unrotated space—allowing 4-step and 8-step LoRAs to run cleanly on 1-byte INT8 ConvRot checkpoints **without breaking Hadamard rotation and without doubling VRAM to 35 GB**.
   - Verified mathematically to `< 1e-4` max absolute difference in [`test_convrot_fused_unrotation_matches_compact_u8_with_lora`](file:///c:/repos/rti/runner/src-tauri/src/inference/sensenova_mot.rs).

---

## 5. Deep Dive #3: Pure-Rust `SenseNova-U1.6-8B-MoT` (`NEO-unify`) Unified Image Gen & Editing

**Source files:** [`sensenova_mot.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/sensenova_mot.rs), [`sensenova_pipeline.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/sensenova_pipeline.rs)

Instead of porting a multi-component pipeline (CLIP + T5 + Flux + separate IP-Adapter/ControlNet + VAE), RTI implements SenseNova-U1.6's **VAE-free, encoder-free 42-layer Mixture-of-Transformers (`NEO-unify`)** completely in Rust:

- **Zero-`im2col` GEMM Patchify & `2×2` Dense Merge:** Both `patch_embedding` (`Conv2d(3→1024, k=16, s=16)`) and `dense_embedding` (`Conv2d(1024→4096, k=2, s=2)`) have `stride == kernel_size`, so RTI pre-reshapes and pre-transposes their kernels at load time into `[768, 1024]` and `[4096, 4096]` contiguous matrices—replacing 2D convolutions with pure `cuBLAS` GEMMs!
- **Immutable 42-Layer Understanding Prefix KV-Cache:** Text prompts and single/multi-reference editing images (`Image-1`, `Image-2`, ...) pass through the 42-layer understanding branch **once** (with block-causal bidirectional intra-image attention), producing an immutable `PrefixKvCache`. Across all flow-matching denoising steps (`4`, `8`, or `50`) and CFG branches, only the `_mot_gen` generation branch runs, concatenating `[prefix_K, gen_K]` read-only without cloning or mutating prefix KV tensors.
- **Chunked-Q GQA SDPA (`ATTN_Q_CHUNK = 1024`) with FP32 Softmax:** Keeps memory bounded even at native **`4096×4096`** (`128×128 = 16,384` visual tokens) while preserving full FP32 softmax stability across 32 Q / 8 KV grouped heads and 3D split QK-RMSNorm (`t:64`, `h:32`, `w:32`).
- **4-Format Auto-Loader + Dual LoRA Namespace Support:** One loader transparently opens 8-shard HF BF16 (`model.safetensors.index.json`), consolidated Native BF16, Native FP8 `E4M3FN` W8A8 (`group_size=0`), and Native INT8 ConvRot W8A8 (`group_size=256`), plus both official HF (`language_model.model.layers...`) and ComfyUI (`diffusion_model.layers...`) 4-step/8-step `.safetensors` LoRA files.

---

## 6. Deep Dive #4: Cinema Video Engineering Beyond Vanilla `MiniMax-H3`

**Source files:** [`minimax_dit.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/minimax_dit.rs), [`minimax_dwd.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/minimax_dwd.rs), [`minimax_pipeline.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/minimax_pipeline.rs)

RTI extends the base MiniMax-H3 video+audio architecture with production filmmaking optimizations not present in the original Python inference script:

1. **Decoder-Free `pi-H3` 2-Step & 4-Step DWD (`SolH3DWDHead`):** Replaces the 36-layer 3D Causal Video VAE decoder with an 8-layer pure-Rust direct pixel head, cutting video+audio synthesis time by **~10×** while preserving native 32 kHz stereo dialogue and SFX.
2. **Zero-Roundtrip Dual-Head `.safetensors` Latent Tail Continuation:** Standard I2V shot chaining encodes clip $N$ to lossy H.264 MP4, extracts a PNG, and re-encodes it through the Video VAE—accumulating compression blur and color drift across multi-shot films. RTI emits an exact `.safetensors` latent tail checkpoint alongside each MP4 so clip $N+1$ conditions directly on raw DiT latents (modulo-5 aligned: `5` frames = 2 latents or `22` frames = 7 latents) with **zero pixel/codec roundtrip loss**.
3. **MovieRoll Long-Horizon Stabilization:**
   - **P5 Context Noise (`apply_context_noise_patches`):** Applies deterministic noise (`sigma = 0.02–0.05`) to clean history latents while pinning AdaLN timestep at `0.999` to suppress autoregressive drift.
   - **Sink+Recent + HieraKV Sequence Compaction (`compact_hierakv_sequence`):** Shallow DiT blocks `[0..k)` attend to `{Shot-0 Sink, Mid-Anchors, Recent}`, then compact the sequence in-place before block `k` so deep blocks `[k..50)` attend strictly to `{Sink, Recent}`—bounding attention cost while locking character and set identity across 30+ chained takes.
   - **Continuous Raised-Cosine MultiDiffusion:** Blends overlapping modulo-5 aligned sliding windows with per-window event prompts (`window_prompts`) to generate uninterrupted `>15s` single-take cinema shots.

---

## 7. Deep Dive #5: Audio Synthesis, Zero-Copy Loading & Defense-in-Depth Security

- **Load-Time PyTorch `weight_norm` Fusion (`ACE-Step 1.5` Oobleck Audio VAE):** In [`acestep_oobleck.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/acestep_oobleck.rs), `fuse_weight_norm` folds every `Conv1d` and `ConvTranspose1d` `(weight_g, weight_v)` pair into a single static kernel $W = g \cdot v / (\|v\|_2 + 10^{-12})$ in FP32 at load time, eliminating runtime L2-norm reductions across all 48 kHz stereo decoder layers.
- **Zero-Copy Aligned `memmap2` Ingestion + LUT FP8 Decoding:** [`safetensors_loader.rs`](file:///c:/repos/rti/runner/src-tauri/src/inference/safetensors_loader.rs) maps multi-gigabyte `.safetensors` files directly via `Mmap`, checks pointer alignment to stream `BF16`/`F16`/`F32` slices straight into CUDA without intermediate host copies, decodes `F8_E4M3` via a precomputed 256-entry FP32 lookup table, and streams signed `I8` bytes directly to GPU `U8` tensors.
- **Coordinated Multi-Model Resident GPU Cache Handoff:** On 128 GB systems, active models (`MiniMax-H3`, `SeedVR2`, `SenseNova-U1.6`, `ACE-Step 1.5`) stay hot in GPU memory across back-to-back jobs, with automatic cross-pipeline eviction when switching modalities so VRAM never fragments or OOMs.
- **Strict `.safetensors`-Only Security Perimeter:** Enforced at every layer—pre-stat extension checks, 8-byte little-endian header validation (`MAX_SAFETENSORS_HEADER_BYTES = 100 MB`), symlink rejection, canonicalized enclave path confinement, and zero Python/pickle execution surface anywhere in the server or runner.
