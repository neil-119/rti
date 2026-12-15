//! Integration test for MiniMax H3 autoregressive multi-chunk chaining on CUDA.

use std::path::Path;
use rti_runner::inference::minimax_pipeline::generate_minimax_h3_video_duration;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_minimax_h3_chained_multi_chunk_generation() {
    let models_dir = Path::new("c:/repos/rti/models/minimax-h3");
    let output_mp4 = Path::new("c:/repos/rti/sample_output/minimax_h3_chained_demo.mp4");

    if !models_dir.exists() {
        eprintln!("Models dir {:?} not found, skipping integration test", models_dir);
        return;
    }

    let prompt = "a man shouting passionately, 'Hello world!' with natural continuous speech and ambient sound";
    println!("Testing MiniMax H3 multi-chunk chaining (2 chunks, ~1.4s duration)...");

    let res = generate_minimax_h3_video_duration(
        prompt,
        models_dir,
        output_mp4,
        1.4, // Request 1.4s duration (2 chunks, 33 frames)
        6,   // 6 fast steps per chunk
        0,   // CUDA device 0
    );

    assert!(res.is_ok(), "Generation failed: {:?}", res.err());
    assert!(output_mp4.exists(), "Output MP4 not found at {:?}", output_mp4);

    let metadata = std::fs::metadata(output_mp4).expect("Failed to read MP4 metadata");
    println!("Generated Chained MP4 size: {} bytes", metadata.len());
    assert!(metadata.len() > 10_000, "MP4 file is suspiciously small");

    // Verify both video and audio streams using ffprobe
    let probe_out = std::process::Command::new("ffprobe")
        .args(&[
            "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,sample_rate,channels,duration,nb_frames",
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
