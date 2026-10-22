$ErrorActionPreference = 'Stop'

$env:PATH = "$env:USERPROFILE\.cargo\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin;$env:PATH"
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
$env:NVCC_PREPEND_FLAGS = "-Xcompiler /Zc:preprocessor -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING"

Set-Location runner\src-tauri
cargo test --test test_minimax_audio_video --release --features cuda -- --nocapture
