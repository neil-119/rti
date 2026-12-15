//! Pure Rust implementation of `inclusionAI/Ming-3.0-tts-0.5B` using Hugging Face Candle.

pub mod audio;
pub mod model;
pub mod tokenizer;

pub use audio::{
    clean_utterance_boundaries, convert_campplus_onnx_to_safetensors, extract_kaldi_fbank_80,
    read_wav_mono, resample_linear, stitch_utterance_chunks, trim_trailing_silence,
    write_wav_file, AUDIO_FREQ_BINS, AUDIO_HEAD_OUT_DIM, AUDIO_HOP_LENGTH, AUDIO_N_FFT,
    AUDIO_UPSAMPLE_FACTOR,
};
#[cfg(test)]
pub use model::create_test_safetensors;
pub use model::{
    clear_resident_ming_cache, BatchNorm1dEval, CamConv1d, CamConv2d, CamDenseTdnnLayer,
    CamFcmBasicBlock, CamPlusPlusExtractor, CamTransitLayer, DeterministicRng, DiTBlock,
    Ming3TtsConfig, Ming3TtsPipeline, MingAggregator, MingAudioVaeDecoder, MingAudioVaeEncoder,
    MingFlowMatchingDiT, MingQwenBackbone, QwenAttention, QwenBlock, QwenMlp,
    CAMPPLUS_SAFETENSORS_HF_URL,
};
pub use tokenizer::{
    build_atempo_filter_string, build_ming_instruction_caption, normalize_ming_emotion,
    normalize_ming_pitch, normalize_ming_speed, normalize_ming_volume, split_into_utterances,
    ParalinguisticProcessor, SpokenUtterance, TOKEN_AUDIO_PATCH, TOKEN_AUDIO_START,
    TOKEN_ENDOFTEXT, TOKEN_IM_END, TOKEN_IM_START, TOKEN_VISION_END, TOKEN_VISION_PAD,
    TOKEN_VISION_START,
};
