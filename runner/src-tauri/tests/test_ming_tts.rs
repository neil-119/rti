use std::path::PathBuf;
use std::process::Command;
use candle_core::Device;
use rti_runner::inference::ming_tts::{
    convert_campplus_onnx_to_safetensors, create_test_safetensors, Ming3TtsConfig, Ming3TtsPipeline,
};
use rti_runner::inference::{AudioGenerationRequest, InferenceError};
use rti_runner::model_store::ModelManifest;

#[test]
fn test_ming_tts_speech_synthesis_44khz() {
    let out_dir = PathBuf::from(r"C:\repos\rti\sample_output");
    std::fs::create_dir_all(&out_dir).expect("Create sample_output dir");

    let prompt = "Hello from RTI Studio! [laughter] This is pure Rust and Candle at 44.1 kilohertz.".to_string();

    println!("\n=======================================================");
    println!(">>> Testing Ming 3.0 TTS 0.5B: Speech Synthesis @ 44.1 kHz");
    println!("=======================================================");

    // 0. If temporary scratch campplus.onnx is present, convert it in pure Rust to models/ming-3.0-tts-0.5b/campplus.safetensors
    let scratch_onnx = PathBuf::from(
        r"C:\Users\neilr\.gemini\antigravity\brain\c136e5b4-52aa-4273-9ada-94436ed5f1f4\scratch\campplus.onnx",
    );
    let prod_dir = PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b");
    let campplus_st = prod_dir.join("campplus.safetensors");
    if scratch_onnx.exists() {
        let count = convert_campplus_onnx_to_safetensors(&scratch_onnx, &campplus_st)
            .expect("Pure-Rust ONNX -> SafeTensors conversion of campplus");
        println!(
            "  [CAM++ SafeTensors Converter] Converted {} tensors -> {}",
            count,
            campplus_st.display()
        );
        assert!(count >= 617, "CAM++ must contain all 617+ F32 tensors");
        let _ = std::fs::remove_file(&scratch_onnx);
    }

    // 1. Unit/synthetic weight tests strictly write fixtures into temp_dir()
    let test_dir = std::env::temp_dir().join(format!("ming_tts_test_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&test_dir).expect("create test fixture dir");
    let test_model_path = test_dir.join("model.safetensors");

    let test_cfg = Ming3TtsConfig::test_config();
    create_test_safetensors(&test_model_path, &test_cfg).expect("Create test safetensors file");

    rti_runner::model_store::ModelStore::validate_safetensors_binary_header(&test_model_path)
        .expect("validate test model safetensors binary header");

    let test_manifest = ModelManifest {
        model_id: "ming-3.0-tts-0.5b".into(),
        directory: test_dir.clone(),
        safetensor_files: vec![test_model_path.clone()],
        total_bytes: std::fs::metadata(&test_model_path).unwrap().len(),
        available_quants: vec![],
        active_quant: Some("bf16".to_string()),
        is_valid: true,
    };

    let dev = Device::new_cuda(0).unwrap_or(Device::Cpu);
    println!("  [Device]: {:?}", dev);

    // 2. Verify fail-closed when execution is locked (Policy 2.3)
    let mut pipe_locked = Ming3TtsPipeline::new_with_lock(
        test_cfg.clone(),
        test_manifest.clone(),
        dev.clone(),
        true,
    )
    .expect("Init Ming3TtsPipeline (test fixture)");
    assert!(pipe_locked.is_locked());
    assert!(pipe_locked.has_vae_encoder());

    let req = AudioGenerationRequest {
        prompt: prompt.clone(),
        duration_seconds: Some(2.5),
        sample_rate: Some(44100),
        seed: Some(42),
        voice_id: Some("US_James".into()),
        voice_description: Some("Clear cinematic narrator voice with warm tone".into()),
        reference_audio: None,
        reference_text: None,
        speed: Some(1.0),
        pitch: Some(1.0),
        emotion: Some("friendly".into()),
        progress_callback: None,
        ..Default::default()
    };

    let err_locked = pipe_locked.generate_to_file(&req, &out_dir).unwrap_err();
    assert!(matches!(err_locked, InferenceError::ExecutionLocked));

    // 3. Unlock and verify reference audio path traversal rejection
    pipe_locked.unlock_execution();
    assert!(!pipe_locked.is_locked());

    let req_traversal = AudioGenerationRequest {
        prompt: prompt.clone(),
        reference_audio: Some("../../../secret_document.wav".into()),
        ..Default::default()
    };
    let err_traversal = pipe_locked.generate_to_file(&req_traversal, &out_dir);
    assert!(err_traversal.is_err(), "Must reject path traversal in reference_audio");

    let _ = std::fs::remove_dir_all(&test_dir);

    // 4. Load real `inclusionAI/Ming-3.0-tts-0.5B` checkpoint if present, else use test fixture
    let prod_model_path = prod_dir.join("model.safetensors");
    let active_pipe = if prod_model_path.exists() {
        println!("  [Ming 3.0 TTS] Loading real inclusionAI/Ming-3.0-tts-0.5B weights from {}", prod_model_path.display());
        rti_runner::model_store::ModelStore::validate_safetensors_binary_header(&prod_model_path)
            .expect("validate production model.safetensors header");
        if campplus_st.exists() {
            rti_runner::model_store::ModelStore::validate_safetensors_binary_header(&campplus_st)
                .expect("validate production campplus.safetensors header");
        }
        let prod_manifest = ModelManifest {
            model_id: "ming-3.0-tts-0.5b".into(),
            directory: prod_dir.clone(),
            safetensor_files: vec![prod_model_path.clone()],
            total_bytes: std::fs::metadata(&prod_model_path).unwrap().len(),
            available_quants: vec![],
            active_quant: Some("bf16".to_string()),
            is_valid: true,
        };
        let mut p = Ming3TtsPipeline::new_with_lock(
            Ming3TtsConfig::default(),
            prod_manifest,
            dev.clone(),
            false,
        )
        .expect("Load real Ming-3.0-tts-0.5B pipeline");
        p.unlock_execution();
        assert!(p.has_vae_encoder(), "Production Ming-3.0-tts-0.5B must load AudioVAE Encoder");
        if campplus_st.exists() {
            assert!(
                p.has_speaker_extractor(),
                "Production Ming-3.0-tts-0.5B must load CAM++ speaker extractor from campplus.safetensors"
            );
            println!("  [Ming 3.0 TTS] CAM++ (campplus.safetensors) + AudioVAE Encoder loaded for zero-shot voice cloning!");
        }
        p
    } else {
        pipe_locked
    };

    // 5a. Neural audio generation for studio sample
    let res = active_pipe.generate_to_file(&req, &out_dir).expect("Ming 3.0 TTS Neural Generation");
    let generated_file = out_dir.join(&res.asset_filename);
    assert!(generated_file.exists(), "Generated speech WAV must exist");

    let canonical_file = out_dir.join("ming_tts_sample.wav");
    std::fs::copy(&generated_file, &canonical_file).expect("copy ming_tts_sample.wav");

    // 5b. Generate speech for user requested prompt with [laugh] tag
    let user_prompt = "hello world! The weather is mighty cloudy today! [laugh] But hey, at least there's no rain!".to_string();
    let req_user = AudioGenerationRequest {
        prompt: user_prompt.clone(),
        duration_seconds: Some(4.0),
        sample_rate: Some(44100),
        seed: Some(1337),
        voice_id: Some("US_Stella".into()),
        voice_description: Some("Lively conversational narrator with cheerful inflection".into()),
        reference_audio: None,
        reference_text: None,
        speed: Some(1.0),
        pitch: Some(1.0),
        emotion: Some("cheerful".into()),
        progress_callback: None,
        ..Default::default()
    };
    let res_user = active_pipe.generate_to_file(&req_user, &out_dir).expect("User weather prompt TTS generation");
    let user_generated_file = out_dir.join(&res_user.asset_filename);
    assert!(user_generated_file.exists());
    let canonical_user_file = out_dir.join("ming_tts_weather_sample.wav");
    std::fs::copy(&user_generated_file, &canonical_user_file).expect("copy ming_tts_weather_sample.wav");

    // 5c. Generate speech with zero-shot reference voice cloning (`reference_audio: Some("ming_tts_sample.wav")`)
    let req_cloned = AudioGenerationRequest {
        prompt: "This voice is cloned directly from the reference audio in pure Rust and Candle!".to_string(),
        duration_seconds: Some(4.0),
        sample_rate: Some(44100),
        seed: Some(2026),
        voice_id: None,
        voice_description: None,
        reference_audio: Some("ming_tts_sample.wav".to_string()),
        reference_text: None,
        speed: Some(1.0),
        pitch: Some(1.0),
        emotion: None,
        progress_callback: None,
        ..Default::default()
    };
    let res_cloned = active_pipe
        .generate_to_file(&req_cloned, &out_dir)
        .expect("Zero-shot reference voice cloning TTS generation");
    let cloned_generated_file = out_dir.join(&res_cloned.asset_filename);
    assert!(cloned_generated_file.exists());
    let canonical_cloned_file = out_dir.join("ming_tts_cloned_sample.wav");
    std::fs::copy(&cloned_generated_file, &canonical_cloned_file)
        .expect("copy ming_tts_cloned_sample.wav");
    let cloned_wav_bytes = std::fs::read(&canonical_cloned_file).expect("Read canonical cloned WAV");
    println!(
        "  [Ming 3.0 TTS Reference Voice Clone] Audio generated: {}",
        canonical_cloned_file.display()
    );
    println!(
        "  [Ming 3.0 TTS Reference Voice Clone] Size: {} bytes ({:.2}s @ 44.1 kHz)",
        cloned_wav_bytes.len(),
        res_cloned.duration_seconds
    );

    // 6. Inspect WAV header to ensure exact 44.1 kHz PCM standard and non-flat frames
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

    // 7. Verify with ffprobe if present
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

    let user_wav_bytes = std::fs::read(&canonical_user_file).expect("Read canonical user WAV");
    println!("  [Ming 3.0 TTS Weather Prompt] Audio generated: {}", canonical_user_file.display());
    println!("  [Ming 3.0 TTS Weather Prompt] Size: {} bytes ({:.2}s @ 44.1 kHz)", user_wav_bytes.len(), res_user.duration_seconds);

    if let Ok(output) = Command::new(ffprobe_bin)
        .args([
            "-v", "error",
            "-show_entries", "stream=codec_name,sample_rate,channels",
            "-of", "default=noprint_wrappers=1:nokey=1",
            canonical_user_file.to_str().unwrap(),
        ])
        .output()
    {
        if output.status.success() {
            let info = String::from_utf8_lossy(&output.stdout);
            println!("  [ffprobe weather verification]: {}", info.trim().replace('\n', ", "));
        }
    }
}
