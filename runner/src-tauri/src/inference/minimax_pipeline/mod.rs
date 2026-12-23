//! Pure Rust MiniMax H3 Video+Audio Generation Pipeline.

pub mod media;
pub mod runner;
pub mod types;

pub use media::{extract_frame_rgb, probe_media_dimensions};
pub use runner::{
    clear_resident_minimax_cache, generate_minimax_h3_video,
    generate_minimax_h3_video_chained, generate_minimax_h3_video_chained_with_options,
    generate_minimax_h3_video_chained_with_progress, generate_minimax_h3_video_duration,
    generate_minimax_h3_video_with_options, generate_minimax_h3_video_with_resolution,
};
pub use types::{
    adapt_ref_image_dims, align_frame_count, build_flow_matching_sigmas,
    compute_multidiffusion_windows, euler_flow_step, lightx2v_turbo_shifts,
    lightx2v_turbo_sigmas, load_latent_tail_safetensors, piflow_dwd_max_raw_t,
    piflow_dwd_schedule_params, piflow_sigmas, raised_cosine_window_weights, res_multistep_step,
    save_latent_tail_safetensors, seeded_randn, simple_flow_sigmas, temporal_shape,
    video_latent_t, LoadedLatentTail, MdWindow, MiniMaxChainedOptions, MiniMaxSampler,
    AUDIO_LATENTS_PER_SEC, MINIMAX_FPS,
};
