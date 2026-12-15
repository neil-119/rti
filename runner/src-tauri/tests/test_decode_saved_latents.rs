//! Re-decodes saved flow-matched latents via MiniMax Video VAE in seconds.

use std::path::{Path, PathBuf};
use std::time::Instant;
use candle_core::{DType, Device};
use rti_runner::inference::minimax_vae::MiniMaxH3VideoVAE;
use rti_runner::inference::safetensors_loader::SafeTensorsFile;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_decode_saved_latents() {
    let dev = Device::new_cuda(0).unwrap();
    let dtype = DType::BF16;
    let model_dir = PathBuf::from("C:\\repos\\rti\\models\\minimax-h3");
    let vae_path = model_dir.join("minimax_h3_video_vae_int8_convrot.safetensors");
    let lat_path = PathBuf::from("C:\\repos\\rti\\sample_output\\minimax_pure_rust_latents.safetensors");

    let sf = SafeTensorsFile::open(&lat_path).unwrap();
    let latents = sf.load_tensor("latents", &dev, dtype).unwrap();
    println!("Loaded saved latents: {:?}", latents.dims());

    let vae = MiniMaxH3VideoVAE::load(&vae_path, &dev, dtype).unwrap();
    let t0 = Instant::now();
    let video = vae.decode(&latents, &dev).unwrap();
    println!("Decoded in {:.2?}! Shape: {:?}", t0.elapsed(), video.dims());

    let width = video.dim(4).unwrap();
    let height = video.dim(3).unwrap();
    let size_arg = format!("{}x{}", width, height);

    let output_mp4 = PathBuf::from("C:\\repos\\rti\\sample_output\\woman_makeup.mp4");
    let video_cpu = video.to_device(&Device::Cpu).unwrap();
    let video_perm = video_cpu.get(0).unwrap().permute((1, 2, 3, 0)).unwrap().contiguous().unwrap();
    let video_f32 = video_perm.to_dtype(DType::F32).unwrap();
    let clamped = video_f32.clamp(0.0f32, 1.0f32).unwrap();
    let scaled = (clamped * 255.0f64).unwrap();
    let u8_tensor = scaled.to_dtype(DType::U8).unwrap();
    let raw_bytes: Vec<u8> = u8_tensor.flatten_all().unwrap().to_vec1().unwrap();
    println!("Raw video bytes ready: {} bytes ({}x{})", raw_bytes.len(), width, height);

    let ffmpeg_bin = if Path::new("C:\\bin\\ffmpeg.exe").exists() {
        "C:\\bin\\ffmpeg.exe"
    } else {
        "ffmpeg"
    };

    let mut child = std::process::Command::new(ffmpeg_bin)
        .args(&[
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", &size_arg,
            "-pix_fmt", "rgb24",
            "-r", "16",
            "-i", "-",
            "-c:v", "libx264",
            "-crf", "14",
            "-pix_fmt", "yuv420p",
            output_mp4.to_str().unwrap(),
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();

    {
        use std::io::Write;
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(&raw_bytes).unwrap();
    }
    let _ = child.wait_with_output().unwrap();

    let frame_pat = PathBuf::from("C:\\repos\\rti\\sample_output\\woman_makeup_frame_%02d.png");
    let _ = std::process::Command::new(ffmpeg_bin)
        .args(&[
            "-y",
            "-i", output_mp4.to_str().unwrap(),
            "-vf", "fps=3",
            frame_pat.to_str().unwrap(),
        ])
        .output();

    println!("SUCCESS! Re-decoded video written to {:?}", output_mp4);
}
