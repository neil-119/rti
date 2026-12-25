export const SAFETENSORS_MODEL_CATALOG = [
    {
        model_id: 'minimax-h3-pi-4step-dwd-int8.safetensors',
        id: 'minimax-h3-pi-4step-dwd-int8.safetensors',
        family: 'Lakonik pi-H3 1.5 4-Step DWD (High-Fidelity MiniMax H3 without Video VAE Decoder)',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot base + pi-H3 1.5 4-step DWD INT8 ConvRot adapter safetensors',
        recommended: true,
        files: [
            'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
            'pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors',
            'minimax_h3_audio_vae_fp32.safetensors',
            'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
        ],
        capabilities: [
            '4-step-dwd-video-audio',
            'high-fidelity-cinema',
            'text-to-video-audio',
            'first-last-frame-conditioning',
            'native-speech-audio',
            'decoder-free-video',
            'dual-head-latent-continuation',
            'movieroll-context-noise',
            'hierakv-sink-recent',
            'multidiffusion-long-take'
        ],
        description: 'Recommended default for fastest 4-step synced 24 fps video + 32 kHz stereo audio (T2VA/I2VA/FL2VA) with MovieRoll MultiDiffusion (16-60s), HieraKV, and latent-tail chaining. Does NOT support voice cloning or multi-image <Picture> swaps; use minimax-h3-ref2va-turbo-4step-int8.safetensors when voice cloning or reference identity lock is needed.',
        recommended_defaults: { duration_sec: 10, aspect_ratio: '16:9', steps: 4 }
    },
    {
        model_id: 'minimax-h3-ref2va-turbo-4step-int8.safetensors',
        id: 'minimax-h3-ref2va-turbo-4step-int8.safetensors',
        family: 'LightX2V MiniMax-H3 Ref2VA Turbo 4-Step (Voice Cloning & Multi-Reference)',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot Ref2VA base + BF16 LightX2V 4-step v1.0 768p LoRA safetensors',
        recommended: true,
        files: [
            'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
            'minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors',
            'minimax_h3_video_vae_int8_convrot.safetensors',
            'minimax_h3_audio_vae_fp32.safetensors',
            'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
        ],
        capabilities: [
            'reference-to-video-audio',
            'multi-image-reference',
            'native-voice-cloning',
            'reference-voice-lipsync',
            '768p-turbo-4step',
            'native-speech-audio'
        ],
        description: 'Recommended default whenever you need native <Audio 1> voice cloning, lip-sync, or longer-horizon multi-image (<Picture 1..9>) character/style consistency. Fast 4-step Euler flow-matching (CFG=1.0, shift_v=6.0 / shift_a=3.0).',
        recommended_defaults: { duration_sec: 5, aspect_ratio: '16:9', steps: 4 }
    },
    {
        model_id: 'minimax-h3-ref2va-turbo-8step-int8.safetensors',
        id: 'minimax-h3-ref2va-turbo-8step-int8.safetensors',
        family: 'LightX2V MiniMax-H3 Ref2VA Turbo 8-Step (High-Fidelity Voice Cloning)',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot Ref2VA base + BF16 LightX2V 8-step v1.1 768p LoRA safetensors',
        recommended: true,
        files: [
            'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
            'minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors',
            'minimax_h3_video_vae_int8_convrot.safetensors',
            'minimax_h3_audio_vae_fp32.safetensors',
            'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
        ],
        capabilities: [
            'reference-to-video-audio',
            'multi-image-reference',
            'native-voice-cloning',
            'reference-voice-lipsync',
            '768p-turbo-8step',
            'high-fidelity-cinema',
            'native-speech-audio'
        ],
        description: 'Higher-fidelity 8-step LightX2V Ref2VA Turbo (v1.1 768p LoRA, video_shift=12.0 / audio_shift=3.0) for crisp lip-synced <Audio 1..3> voice cloning, multi-image (<Picture 1..9>) consistency, and stackable Combat/Anime LoRAs.',
        recommended_defaults: { duration_sec: 10, aspect_ratio: '16:9', steps: 8, video_shift: 12.0, audio_shift: 3.0 }
    },
    {
        model_id: 'minimax-h3-lora-combat-v2.safetensors',
        id: 'minimax-h3-lora-combat-v2.safetensors',
        family: 'JOKER141 MiniMax-H3 Combat Base V2 LoRA (Action & Hit Reactions)',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'BF16 Rank-16 MiniMax-H3 LoRA (155 MB, saved in minimax-h3/loras/)',
        recommended: true,
        files: ['loras/H3_Combat_V2.safetensors'],
        capabilities: ['lora-adapter', 'combat-motion', 'hit-reactions', 'stunt-finishers'],
        description: 'Swappable combat velocity & hit-reaction LoRA for MiniMax-H3 Ref2VA (strength 0.5-0.8). Triggers: empty for natural motion, `prfight2` for intense fights, `prfight2, prfin1` for heavy finishers. Pair with 0.3-0.6s action beats and finish strikes before spoken dialogue.',
        recommended_defaults: { name: 'H3_Combat_V2.safetensors', strength: 0.65 }
    },
    {
        model_id: 'minimax-h3-lora-combat-v3.safetensors',
        id: 'minimax-h3-lora-combat-v3.safetensors',
        family: 'JOKER141 MiniMax-H3 Combat V3 LoRA (Latest Combat Booster)',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'BF16 Rank-16 MiniMax-H3 LoRA (155 MB, saved in minimax-h3/loras/)',
        files: ['loras/H3_COMBAT_V3.safetensors'],
        capabilities: ['lora-adapter', 'combat-motion', 'hit-reactions', 'stunt-finishers'],
        description: 'Updated Combat V3 action booster LoRA from JOKER141/MiniMax-H3-Combat-Base-V2 (strength 0.5-0.8; triggers: `prfight2`, `prfin1`).',
        recommended_defaults: { name: 'H3_COMBAT_V3.safetensors', strength: 0.65 }
    },
    {
        model_id: 'minimax-h3-lora-anime.safetensors',
        id: 'minimax-h3-lora-anime.safetensors',
        family: 'JOKER141 H3-ANIME-LORA (2D Anime Motion & Style)',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'BF16 Rank-16 MiniMax-H3 LoRA (155 MB, saved in minimax-h3/loras/)',
        recommended: true,
        files: ['loras/h3_anime_lora.safetensors'],
        capabilities: ['lora-adapter', 'anime-style', '2d-sakuga-motion'],
        description: 'Zero-trigger 2D anime motion & rendering LoRA (JOKER141/H3-ANIME-LORA). Eliminates stiff CG looks in fast anime fights while preserving reference character art. Recommended strength: 0.6-0.7 on Pass 1 (high-noise motion), 0.3 on Pass 2 (low-noise polish).',
        recommended_defaults: { name: 'h3_anime_lora.safetensors', strength: 0.6 }
    },
    {
        model_id: 'minimax-h3-pi-2step-dwd-int8.safetensors',
        id: 'minimax-h3-pi-2step-dwd-int8.safetensors',
        family: 'Lakonik pi-H3 1.5 2-Step DWD (MiniMax H3 without Video VAE Decoder)',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot base + pi-H3 1.5 2-step DWD INT8 ConvRot adapter safetensors',
        recommended: true,
        files: [
            'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
            'pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors',
            'minimax_h3_audio_vae_fp32.safetensors',
            'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
        ],
        capabilities: [
            '2-step-dwd-video-audio',
            'text-to-video-audio',
            'first-last-frame-conditioning',
            'native-speech-audio',
            'decoder-free-video'
        ],
        description: 'Ultra-fast 2-step Direct Wavelet Decoding synchronized video + audio engine.',
        recommended_defaults: { duration_sec: 10, aspect_ratio: '16:9', steps: 2 }
    },
    {
        model_id: 'minimax-h3-fl2va-int8.safetensors',
        id: 'minimax-h3-fl2va-int8.safetensors',
        family: 'MiniMax H3 Video+Audio (T2VA / FL2VA)',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot safetensors bundle',
        files: [
            'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
            'minimax_h3_video_vae_int8_convrot.safetensors',
            'minimax_h3_audio_vae_fp32.safetensors',
            'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
        ],
        capabilities: ['text-to-video-audio', 'first-last-frame-conditioning', 'native-speech-audio'],
        description: 'MiniMax-H3 FL2VA INT8-ConvRot synchronized video + audio with first/last frame conditioning.'
    },
    {
        model_id: 'minimax-h3-ref2va-int8.safetensors',
        id: 'minimax-h3-ref2va-int8.safetensors',
        family: 'MiniMax H3 Ref2VA Multi-Reference Video+Audio',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot safetensors bundle',
        files: [
            'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
            'minimax_h3_video_vae_int8_convrot.safetensors',
            'minimax_h3_audio_vae_fp32.safetensors',
            'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
        ],
        capabilities: ['reference-to-video-audio', 'multi-image-reference', 'reference-voice-lipsync', 'native-speech-audio'],
        description: 'MiniMax-H3 Ref2VA multi-image reference and lip-synced audio generation.'
    },
    {
        model_id: 'minimax-h3-fastvideo-8step.safetensors',
        id: 'minimax-h3-fastvideo-8step.safetensors',
        family: 'FastVideo FastH3 8-Step Distilled',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'INT8 Distilled safetensors',
        files: ['fastvideo_fasth3_8step_int8.safetensors'],
        capabilities: ['fast-text-to-video-audio', 'rapid-prototyping'],
        description: '8-step distilled FastVideo variant of MiniMax-H3 for rapid iteration.'
    },
    {
        model_id: 'wan-2.1-t2v-14b-fp8.safetensors',
        id: 'wan-2.1-t2v-14b-fp8.safetensors',
        family: 'Wan 2.1 14B Cinema',
        modality: 'video+audio',
        weights_format: 'safetensors',
        quantization: 'FP8 Scaled safetensors',
        files: ['wan2.1_t2v_14B_fp8_e4m3fn.safetensors'],
        capabilities: ['high-resolution-video', 'complex-motion'],
        description: 'Wan 2.1 text-to-video pipeline in pure Rust Candle (.safetensors).'
    },
    {
        model_id: 'ace-music-v1-flash.safetensors',
        id: 'ace-music-v1-flash.safetensors',
        family: 'ACE Music V1 Flash Music Generator (48 kHz Stereo · Default)',
        modality: 'music',
        weights_format: 'safetensors',
        quantization: 'BF16 Looped Qwen3.5-2B LM + Bidirectional FlowText2Music DiT + EAR_VAE2 SpecDecoder safetensors bundle',
        recommended: true,
        files: [
            'lm/model.safetensors',
            'lm/loop/weights.safetensors',
            'dit/weights.safetensors',
            'decoder/weights.safetensors'
        ],
        capabilities: [
            'text-to-music',
            '48khz-stereo-music',
            'instrumental-score',
            'vocal-song-synthesis',
            'abc-musical-score',
            'streaming-windows'
        ],
        description: 'Recommended default 48 kHz stereo music & film score generator (Looped Qwen3.5-2B LM + Bidirectional FlowText2Music DiT + EAR_VAE2 SpecDecoder, streaming up to 10 min).',
        recommended_defaults: { duration_sec: 60, shift: 1.0 }
    },
    {
        model_id: 'ace-step-1.5-turbo.safetensors',
        id: 'ace-step-1.5-turbo.safetensors',
        family: 'ACE-Step 1.5 Turbo Music Generator (48 kHz Stereo)',
        modality: 'music',
        weights_format: 'safetensors',
        quantization: 'BF16 Turbo DiT + Qwen3-Embedding-0.6B + FP32 AutoencoderOobleck safetensors bundle',
        files: [
            'acestep_v15_turbo.safetensors',
            'acestep_qwen3_embedding_0.6b.safetensors',
            'acestep_oobleck_vae.safetensors'
        ],
        capabilities: [
            'text-to-music',
            '48khz-stereo-music',
            'instrumental-score',
            'vocal-song-synthesis',
            'reference-timbre-conditioning'
        ],
        description: '48 kHz stereo music & film score synthesis (10s to 10 min) with BPM, key, and lyric control.',
        recommended_defaults: { duration_sec: 60, shift: 3.0, infer_method: 'ode' }
    },
    {
        model_id: 'seedvr2-3b-int8-convrot.safetensors',
        id: 'seedvr2-3b-int8-convrot.safetensors',
        family: 'SeedVR2 3B Video & Image Super-Resolution (Comfy-Org/SeedVR2)',
        modality: 'upscale',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot 3B NaDiT + FP16 3D Causal EMA VAE safetensors bundle',
        files: ['seedvr2_3b_int8_convrot.safetensors', 'seedvr2_ema_vae_fp16.safetensors'],
        capabilities: [
            'video-super-resolution',
            'image-super-resolution',
            '1-step-diffusion-restoration',
            'wavelet-color-fix'
        ],
        description: 'Pure-Rust + custom CUDA Winograd SeedVR2 1-step video & image super-resolution with causal temporal VAE slicing and Wavelet color fix. Best for PHOTOREALISTIC, live-action, and 3D CGI footage (use SPAN `span-modern-spanimation-2x.safetensors` for 2D anime/cel-shaded animation).',
        recommended_defaults: {
            target_resolution: 1080,
            aspect_ratio: '16:9',
            batch_size: 49,
            temporal_overlap: 9,
            tile_size: 1024,
            color_fix: 'wavelet',
            steps: 1
        }
    },
    {
        model_id: 'span-modern-spanimation-2x.safetensors',
        id: 'span-modern-spanimation-2x.safetensors',
        family: 'SPAN Anime 2D Super-Resolution (AshtakaOOf/safetensored-upscalers)',
        modality: 'upscale',
        weights_format: 'safetensors',
        quantization: 'F32 fused Conv3XC SPAN safetensors (15 MB)',
        files: ['2x_ModernSpanimationV1.safetensors'],
        capabilities: [
            'anime-video-super-resolution',
            'anime-image-super-resolution',
            '2d-cel-lineart-preservation',
            'fast-span-sr'
        ],
        description: 'Pure-Rust Candle SPAN (Swift Parameter-free Attention Network) upscaler. Best for 2D ANIME, cel-shaded animation, and illustration (~100x faster than SeedVR2, razor-sharp clean eyes & flat cel fills with zero photoreal iris hallucination or white ink-edge speckles). Also supports `2x_AniSD_AC_G6i2b_SPAN_190K.safetensors`, `2x_AniSD_G6i1_SPAN_215K.safetensors`, and `4x_SPANkendata.safetensors`.',
        recommended_defaults: {
            target_resolution: 2160,
            aspect_ratio: '16:9'
        }
    },
    {
        model_id: 'animesharp-v4-fast.safetensors',
        id: 'animesharp-v4-fast.safetensors',
        family: 'Kim2091 2x-AnimeSharpV4 (RCAN / RCAN-PU Anime Video Super-Resolution)',
        modality: 'upscale',
        weights_format: 'safetensors',
        quantization: 'BF16/F32 RCAN PixelUnshuffle safetensors (31 MB)',
        files: ['2x-AnimeSharpV4_Fast_RCAN_PU.safetensors', '2x-AnimeSharpV4_RCAN.safetensors'],
        capabilities: [
            'anime-video-super-resolution',
            'anime-image-super-resolution',
            '2d-cel-lineart-preservation',
            'h264-decompression-sr'
        ],
        description: 'Pure-Rust Candle RCAN / RCAN-PU upscaler from Kim2091/2x-AnimeSharpV4. Trained specifically on anime video with H.264/MPEG2 compression artifacts for faithful, artifact-free 2D cel upscaling. Supports both `2x-AnimeSharpV4_Fast_RCAN_PU.safetensors` (fast video default) and `2x-AnimeSharpV4_RCAN.safetensors` (full RCAN).',
        recommended_defaults: {
            target_resolution: 2160,
            aspect_ratio: '16:9'
        }
    },
    {
        model_id: 'seedvr2-7b-int8-convrot.safetensors',
        id: 'seedvr2-7b-int8-convrot.safetensors',
        family: 'SeedVR2 7B Studio Video & Image Super-Resolution (Comfy-Org/SeedVR2)',
        modality: 'upscale',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot 7B NaDiT + FP16 3D Causal EMA VAE safetensors bundle',
        files: ['seedvr2_7b_int8_convrot.safetensors', 'seedvr2_ema_vae_fp16.safetensors'],
        capabilities: [
            'video-super-resolution',
            'image-super-resolution',
            '1-step-diffusion-restoration',
            'wavelet-color-fix'
        ],
        description: 'High-capacity 7B SeedVR2 diffusion restoration model.'
    },
    {
        model_id: 'seedvr2-7b-sharp-int8-convrot.safetensors',
        id: 'seedvr2-7b-sharp-int8-convrot.safetensors',
        family: 'SeedVR2 7B Sharp Video & Image Super-Resolution (Comfy-Org/SeedVR2)',
        modality: 'upscale',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot 7B Sharp NaDiT + FP16 3D Causal EMA VAE safetensors bundle',
        files: ['seedvr2_7b_sharp_int8_convrot.safetensors', 'seedvr2_ema_vae_fp16.safetensors'],
        capabilities: [
            'video-super-resolution',
            'image-super-resolution',
            'crisp-detail-restoration',
            '1-step-diffusion-restoration',
            'wavelet-color-fix'
        ],
        description: 'Crisp high-detail 7B Sharp SeedVR2 restoration variant.'
    },
    {
        model_id: 'ming-3.0-tts-0.5b.safetensors',
        id: 'ming-3.0-tts-0.5b.safetensors',
        family: 'Ming 3.0 TTS Voice Synth',
        modality: 'speech',
        weights_format: 'safetensors',
        quantization: 'BF16 safetensors',
        recommended: true,
        files: ['model.safetensors', 'campplus.safetensors'],
        capabilities: ['zero-shot-voice-cloning', '44.1khz-speech-synthesis'],
        description: 'Recommended zero-shot 44.1 kHz voice cloning & prosody-controlled speech synthesis with CAM++ speaker encoder.'
    },
    {
        model_id: 'sensenova-u1.6-int8-convrot.safetensors',
        id: 'sensenova-u1.6-int8-convrot.safetensors',
        family: 'SenseNova-U1.6 8B MoT Unified Image Gen & Editing (Apache 2.0)',
        modality: 'image',
        weights_format: 'safetensors',
        quantization: 'INT8 ConvRot W8A8 (18.9 GB) + optional 4-step / 8-step distilled LoRA safetensors',
        files: [
            'SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors',
            'SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors',
            'SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors'
        ],
        capabilities: [
            'text-to-image',
            'image-editing',
            'multi-reference-editing',
            '4k-native-resolution',
            '4-step-turbo-lora',
            '8-step-fast-lora',
            'vae-free-mot'
        ],
        description: 'Pure-Rust Candle SenseNova-U1.6-8B-MoT unified Mixture-of-Transformers (VAE-free) text-to-image & single/multi-reference image editor.',
        recommended_defaults: { fast_lora: '8step', aspect_ratio: '16:9' }
    },
    {
        model_id: 'sensenova-u1.6-fp8-e4m3fn.safetensors',
        id: 'sensenova-u1.6-fp8-e4m3fn.safetensors',
        family: 'SenseNova-U1.6 8B MoT FP8 W8A8 Image Gen & Editing (Apache 2.0)',
        modality: 'image',
        weights_format: 'safetensors',
        quantization: 'FP8 E4M3FN W8A8 (18.9 GB) safetensors',
        files: ['SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors'],
        capabilities: ['text-to-image', 'image-editing', 'multi-reference-editing', '4k-native-resolution', 'vae-free-mot'],
        description: 'FP8 E4M3FN W8A8 quantized SenseNova-U1.6-8B-MoT image generator & editor.'
    },
    {
        model_id: 'sensenova-u1.6-bf16.safetensors',
        id: 'sensenova-u1.6-bf16.safetensors',
        family: 'SenseNova-U1.6 8B MoT Full BF16 Image Gen & Editing (Apache 2.0)',
        modality: 'image',
        weights_format: 'safetensors',
        quantization: 'BF16 Consolidated (35.1 GB) or 8-shard HF safetensors',
        files: ['SenseNova-U1.6-BF16.safetensors'],
        capabilities: ['text-to-image', 'image-editing', 'multi-reference-editing', '4k-native-resolution', 'vae-free-mot'],
        description: 'Full BF16 precision SenseNova-U1.6-8B-MoT.'
    },
    {
        model_id: 'sensenova-u1.5-8b-mot-tailsteer.safetensors',
        id: 'sensenova-u1.5-8b-mot-tailsteer.safetensors',
        family: 'SenseNova-U1.5 8B MoT TailSteer Multi-Turn Image Editing (Apache 2.0)',
        modality: 'image',
        weights_format: 'safetensors',
        quantization: 'BF16 sharded safetensors',
        files: ['SenseNova-U1.5-8B-MoT-TailSteer/model.safetensors'],
        capabilities: ['image-editing', 'multi-turn-editing', 'multi-reference-editing', 'vae-free-mot'],
        description: 'Multi-turn TailSteer image editing model.'
    },
    {
        model_id: 'sdxl-base-1.0.safetensors',
        id: 'sdxl-base-1.0.safetensors',
        family: 'Stable Diffusion XL 1.0',
        modality: 'image',
        weights_format: 'safetensors',
        quantization: 'FP16 safetensors',
        files: ['sd_xl_base_1.0.safetensors'],
        capabilities: ['text-to-image', 'keyframe-generation'],
        description: 'Stable Diffusion XL 1.0 base checkpoint in .safetensors.'
    }
];
/** Canonical family slugs permitted as `model_id` / `inventory[].model_id` without `.safetensors` suffix. */
export const ALLOWED_MODEL_FAMILY_IDS = new Set([
    'minimax-h3',
    'minimax-h3-pi-2step-dwd',
    'minimax-h3-pi-4step-dwd',
    'minimax-h3-fastvideo',
    'minimax-h3-fl2va',
    'minimax-h3-ref2va',
    'minimax-h3-ref2va-turbo-4step',
    'minimax-h3-ref2va-turbo-8step',
    'lightx2v-ref2va-turbo',
    'pi-h3',
    'wan-2.1',
    'ltx-video',
    'ace-music-v1-flash',
    'acemusic-flash',
    'ace-step-1.5',
    'ace-step-1.5-turbo',
    'acestep-v15-turbo',
    'seedvr2',
    'seedvr2-3b',
    'seedvr2-7b',
    'span',
    'span-modern-spanimation-2x',
    'animesharp',
    'animesharp-v4',
    'animesharp-v4-fast',
    'animesharp-v4-rcan',
    'sensenova-u1.6-8b-mot',
    'sensenova-u1.5-8b-mot',
    'sensenova',
    'ming-3.0-tts-0.5b',
    'ming-tts',
    'whisper-large-v3',
    'llama-3-1-8b',
    'flux-1-schnell',
    'sdxl-base-1.0'
]);
export const PROHIBITED_WEIGHT_EXTENSIONS = [
    '.ckpt',
    '.pt',
    '.bin',
    '.pth',
    '.pickle',
    '.pkl',
    '.onnx',
    '.gguf',
    '.pb',
    '.h5',
    '.npz',
    '.npy',
    '.msgpack',
    '.tflite',
    '.mlmodel',
    '.engine',
    '.plan',
    '.trt',
    '.tar',
    '.zip'
];
export const ALLOWED_MEDIA_ASSET_EXTENSIONS = new Set([
    '.mp4',
    '.webm',
    '.mov',
    '.mkv',
    '.wav',
    '.mp3',
    '.ogg',
    '.flac',
    '.aac',
    '.m4a',
    '.png',
    '.jpg',
    '.jpeg',
    '.webp',
    '.avif',
    '.safetensors'
]);
export const ALLOWED_IMAGE_ASSET_EXTENSIONS = new Set([
    '.png',
    '.jpg',
    '.jpeg',
    '.webp',
    '.avif'
]);
const CATALOG_MODEL_IDS = new Set(SAFETENSORS_MODEL_CATALOG.map((m) => m.model_id.toLowerCase()));
function hasPathTraversal(value) {
    return value.includes('..') || value.includes('\0');
}
function findProhibitedExtension(lower) {
    return PROHIBITED_WEIGHT_EXTENSIONS.find((ext) => lower.endsWith(ext));
}
/**
 * Strict allowlist validation for model identifiers (`model_id`, `upscale_model_id`, `inventory[].model_id`).
 * Must either end in `.safetensors` OR match an explicit canonical catalog family slug.
 */
export function validateSafetensorsModelId(raw, fieldName = 'model_id') {
    const trimmed = raw.trim();
    if (!trimmed) {
        throw new Error(`${fieldName} must not be empty.`);
    }
    if (hasPathTraversal(trimmed)) {
        throw new Error(`Invalid ${fieldName}: path traversal sequences are prohibited.`);
    }
    const lower = trimmed.toLowerCase();
    const banned = findProhibitedExtension(lower);
    if (banned) {
        throw new Error(`Security policy violation: '${banned}' in ${fieldName} is strictly prohibited. ONLY '.safetensors' weights are permitted.`);
    }
    if (lower.endsWith('.safetensors') || ALLOWED_MODEL_FAMILY_IDS.has(lower) || CATALOG_MODEL_IDS.has(lower)) {
        return;
    }
    throw new Error(`Security policy violation: '${trimmed}' in ${fieldName} is not a verified '.safetensors' weight or canonical catalog family ID.`);
}
/**
 * Strict allowlist validation for explicit weight / latent checkpoint file paths.
 * MUST end in `.safetensors`.
 */
export function validateSafetensorsWeightPath(raw, fieldName = 'weights_path') {
    const trimmed = raw.trim();
    if (!trimmed) {
        throw new Error(`${fieldName} must not be empty.`);
    }
    if (hasPathTraversal(trimmed)) {
        throw new Error(`Invalid ${fieldName}: path traversal sequences are prohibited.`);
    }
    const lower = trimmed.toLowerCase();
    if (!lower.endsWith('.safetensors')) {
        const banned = findProhibitedExtension(lower);
        const detail = banned ? `'${banned}'` : `'${trimmed}'`;
        throw new Error(`Security policy violation: ${detail} in ${fieldName} is strictly prohibited. ONLY '.safetensors' files are permitted.`);
    }
}
/**
 * Validate uploaded/served asset filenames (`PUT /assets/*`, `PUT /runners/:id/assets/:asset_id`).
 * Allows only basename filenames (no path segments or traversal) with allowlisted media/safetensors extensions.
 */
export function validateAssetFilename(raw) {
    const trimmed = raw.trim();
    if (!trimmed || hasPathTraversal(trimmed) || trimmed.includes('/') || trimmed.includes('\\')) {
        throw new Error('Invalid asset filename: must be a single path segment without traversal.');
    }
    const dotIdx = trimmed.lastIndexOf('.');
    const ext = dotIdx >= 0 ? trimmed.slice(dotIdx).toLowerCase() : '';
    if (!ALLOWED_MEDIA_ASSET_EXTENSIONS.has(ext)) {
        throw new Error(`Unsupported or prohibited file extension '${ext || '(none)'}'. Allowed: ${Array.from(ALLOWED_MEDIA_ASSET_EXTENSIONS).join(', ')}.`);
    }
    return trimmed;
}
/**
 * Validate runner inventory entries strictly against the `.safetensors` allowlist.
 */
export function validateRunnerInventory(inventory) {
    if (!Array.isArray(inventory))
        return;
    for (let i = 0; i < inventory.length; i += 1) {
        const item = inventory[i];
        if (!item || typeof item !== 'object') {
            throw new Error(`inventory[${i}] must be an object.`);
        }
        const rec = item;
        if (typeof rec.weights_format === 'string' && rec.weights_format.trim().toLowerCase() !== 'safetensors') {
            throw new Error(`Security policy violation: inventory[${i}].weights_format '${rec.weights_format}' is strictly prohibited.`);
        }
        if (typeof rec.model_id === 'string' && rec.model_id.trim()) {
            validateSafetensorsModelId(rec.model_id, `inventory[${i}].model_id`);
        }
        for (const key of ['weights_path', 'path', 'file', 'filename']) {
            if (typeof rec[key] === 'string' && String(rec[key]).trim()) {
                validateSafetensorsWeightPath(String(rec[key]), `inventory[${i}].${key}`);
            }
        }
    }
}
/**
 * Strict allowlist policy validation for take/job/MCP request payloads.
 * Replaces legacy `JSON.stringify()` regex denylisting with field-aware allowlist checks.
 */
export function validateSafetensorsPolicy(input) {
    if (!input || typeof input !== 'object')
        return;
    const obj = input;
    if (typeof obj.weights_format === 'string' && obj.weights_format.trim().toLowerCase() !== 'safetensors') {
        throw new Error(`Security policy violation: weights_format '${obj.weights_format}' is strictly prohibited. ONLY '.safetensors' is permitted.`);
    }
    for (const field of ['model_id', 'upscale_model_id', 'model']) {
        if (typeof obj[field] === 'string' && String(obj[field]).trim()) {
            validateSafetensorsModelId(String(obj[field]), field);
        }
    }
    for (const field of [
        'weights_path',
        'model_path',
        'lora_path',
        'vae_path',
        'latent_tail_path',
        'file'
    ]) {
        if (typeof obj[field] === 'string' && String(obj[field]).trim()) {
            validateSafetensorsWeightPath(String(obj[field]), field);
        }
    }
    if (typeof obj.sink_frame_path === 'string' && obj.sink_frame_path.trim()) {
        const sink = obj.sink_frame_path.trim();
        if (hasPathTraversal(sink)) {
            throw new Error('Invalid sink_frame_path: path traversal is prohibited.');
        }
        const lower = sink.toLowerCase();
        const ext = lower.lastIndexOf('.') >= 0 ? lower.slice(lower.lastIndexOf('.')) : '';
        if (ext && ext !== '.safetensors' && !ALLOWED_IMAGE_ASSET_EXTENSIONS.has(ext)) {
            throw new Error(`Invalid sink_frame_path extension '${ext}': must be .safetensors or an image.`);
        }
    }
    if (Array.isArray(obj.mid_anchor_paths)) {
        for (let i = 0; i < obj.mid_anchor_paths.length; i += 1) {
            const anchor = obj.mid_anchor_paths[i];
            if (typeof anchor !== 'string' || !anchor.trim())
                continue;
            if (hasPathTraversal(anchor)) {
                throw new Error(`Invalid mid_anchor_paths[${i}]: path traversal is prohibited.`);
            }
            const lower = anchor.trim().toLowerCase();
            const ext = lower.lastIndexOf('.') >= 0 ? lower.slice(lower.lastIndexOf('.')) : '';
            if (ext && ext !== '.safetensors' && !ALLOWED_IMAGE_ASSET_EXTENSIONS.has(ext)) {
                throw new Error(`Invalid mid_anchor_paths[${i}] extension '${ext}': must be .safetensors or an image.`);
            }
        }
    }
    if (Array.isArray(obj.files)) {
        for (let i = 0; i < obj.files.length; i += 1) {
            const f = obj.files[i];
            if (typeof f === 'string' && f.trim()) {
                validateSafetensorsWeightPath(f, `files[${i}]`);
            }
        }
    }
    if (Array.isArray(obj.inventory)) {
        validateRunnerInventory(obj.inventory);
    }
    if (obj.payload && typeof obj.payload === 'object') {
        validateSafetensorsPolicy(obj.payload);
    }
}
export const assertSafetensorsModelId = validateSafetensorsModelId;
