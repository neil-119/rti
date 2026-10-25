use std::path::PathBuf;
use std::process::Command;
use candle_core::Device;
use rti_runner::inference::ming_tts::{Ming3TtsConfig, Ming3TtsPipeline};
use rti_runner::inference::AudioGenerationRequest;
use rti_runner::model_store::ModelManifest;

#[test]
fn test_ming_tts_speech_synthesis_44khz() {
    let out_dir = PathBuf::from(r"C:\repos\rti\sample_output");
    std::fs::create_dir_all(&out_dir).expect("Create sample_output dir");

    let prompt = "Hello from RTI Studio! [laughter] This is pure Rust and Candle at 44.1 kilohertz.".to_string();

    println!("\n=======================================================");
    println!(">>> Testing Ming 3.0 TTS 0.5B: Speech Synthesis @ 44.1 kHz");
    println!("=======================================================");

    let mm_model_path = PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b\model.safetensors");
    let safetensor_files = if mm_model_path.exists() {
        vec![mm_model_path.clone()]
    } else {
        vec![]
    };

    let manifest = ModelManifest {
        model_id: "ming-3.0-tts-0.5b".into(),
        directory: PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b"),
        safetensor_files,
        total_bytes: 0,
        available_quants: vec![],
        active_quant: Some("bf16".to_string()),
        is_valid: true,
    };

    let dev = Device::new_cuda(0).unwrap_or(Device::Cpu);

    let mut pipe = Ming3TtsPipeline::new_with_lock(
        Ming3TtsConfig::default(),
        manifest,
        dev,
        true,
    )
    .expect("Init Ming3TtsPipeline");
    pipe.unlock_execution();

    let req = AudioGenerationRequest {
        prompt: prompt.clone(),
        duration_seconds: Some(2.5),
        sample_rate: Some(44100),
        seed: Some(42),
        voice_id: Some("studio_narrator".into()),
        voice_description: Some("Clear cinematic narrator voice with warm tone".into()),
        reference_audio: None,
        speed: Some(1.0),
        pitch: Some(1.0),
        emotion: Some("friendly".into()),
        progress_callback: None,
    };

    let res = pipe.generate_to_file(&req, &out_dir).expect("Ming 3.0 TTS Generation");
    let generated_file = out_dir.join(&res.asset_filename);
    assert!(generated_file.exists(), "Generated speech WAV must exist");

    let canonical_file = out_dir.join("ming_tts_sample.wav");
    std::fs::copy(&generated_file, &canonical_file).expect("copy ming_tts_sample.wav");

    // Inspect WAV header to ensure exact 44.1 kHz PCM standard
    let wav_bytes = std::fs::read(&canonical_file).expect("Read canonical WAV");
    assert!(wav_bytes.len() > 44, "WAV must have data beyond header");
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    assert_eq!(&wav_bytes[12..16], b"fmt ");

    let sample_rate = u32::from_le_bytes(wav_bytes[24..28].try_into().unwrap());
    assert_eq!(sample_rate, 44100, "WAV must be exactly 44,100 Hz");

    let channels = u16::from_le_bytes(wav_bytes[22..24].try_into().unwrap());
    assert_eq!(channels, 1, "TTS output is mono waveform");

    let bits = u16::from_le_bytes(wav_bytes[34..36].try_into().unwrap());
    assert_eq!(bits, 16, "16-bit PCM");

    // Verify with ffprobe if present
    let ffprobe_bin = if std::path::Path::new(r"C:\bin\ffprobe.exe").exists() {
        r"C:\bin\ffprobe.exe"
    } else {
        "ffprobe"
    };

    if let Ok(output) = Command::new(ffprobe_bin)
        .args([
            "-v", "error",
            "-show_entries", "stream=codec_name,sample_rate,channels",
            "-of", "default=noprint_wrappers=1:nokey=1",
            canonical_file.to_str().unwrap(),
        ])
        .output()
    {
        if output.status.success() {
            let info = String::from_utf8_lossy(&output.stdout);
            println!("  [ffprobe verification]: {}", info.trim().replace('\n', ", "));
        }
    }

    println!("  [Ming 3.0 TTS] Audio generated: {}", canonical_file.display());
    println!("  [Ming 3.0 TTS] Size: {} bytes ({:.2}s @ 44.1 kHz)", wav_bytes.len(), res.duration_seconds);
}
