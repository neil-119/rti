//! Integration test for end-to-end synchronized Audio + Video generation with MiniMax H3.

use std::path::Path;
use rti_runner::inference::minimax_pipeline::generate_minimax_h3_video;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_minimax_h3_synchronized_audio_video_generation() {
    let models_dir = Path::new("c:/repos/rti/models/minimax-h3");
    let output_mp4 = Path::new("c:/repos/rti/sample_output/minimax_h3_hello_world.mp4");

    if !models_dir.exists() {
        eprintln!("Models dir {:?} not found, skipping integration test", models_dir);
        return;
    }

    let prompt = "a close up of an expressive man yelling, \"Hello world!\" with intense emotion and clear synchronized speech, highly detailed 4k";
    println!("Generating MiniMax H3 clip with synchronized audio & video...");

    let res = generate_minimax_h3_video(
        prompt,
        models_dir,
        output_mp4,
        12, // 12 base steps with mid/tail subdivision for natural acoustic formant convergence
        0,  // CUDA device 0
    );

    assert!(res.is_ok(), "Generation failed: {:?}", res.err());
    assert!(output_mp4.exists(), "Output MP4 not found at {:?}", output_mp4);

    let metadata = std::fs::metadata(output_mp4).expect("Failed to read MP4 metadata");
    println!("Generated MP4 size: {} bytes", metadata.len());
    assert!(metadata.len() > 10_000, "MP4 file is suspiciously small");

    // Verify both video and audio streams using ffprobe
    let probe_out = std::process::Command::new("ffprobe")
        .args(&[
            "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,sample_rate,channels",
            "-of", "default=noprint_wrappers=1",
            output_mp4.to_str().unwrap(),
        ])
        .output();

    if let Ok(out) = probe_out {
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("ffprobe stream analysis:\n{}", stdout);
        assert!(stdout.contains("codec_type=video"), "Missing video stream!");
        assert!(stdout.contains("codec_type=audio"), "Missing audio stream!");
        assert!(stdout.contains("channels=2"), "Missing stereo audio channels!");
    }
}
