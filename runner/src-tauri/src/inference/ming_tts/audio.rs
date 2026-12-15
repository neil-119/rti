use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use candle_core::{Device, Result as CandleResult, Tensor};
use safetensors::tensor::{serialize, Dtype as SafeDtype, TensorView};
use super::super::InferenceError;

pub const AUDIO_HOP_LENGTH: usize = 882;
pub const AUDIO_N_FFT: usize = AUDIO_HOP_LENGTH * 4; // 3528
pub const AUDIO_FREQ_BINS: usize = AUDIO_N_FFT / 2 + 1; // 1765
pub const AUDIO_HEAD_OUT_DIM: usize = AUDIO_N_FFT + 2; // 3530
pub const AUDIO_UPSAMPLE_FACTOR: usize = 4;


/// Helper for building standard 44.1 kHz 16-bit PCM WAV headers with arithmetic overflow & NaN guards
pub fn write_wav_file(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> std::io::Result<()> {
    let mut file = File::create(path)?;
    let num_samples = u32::try_from(samples.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let bits_per_sample = 16u16;
    let byte_rate = sample_rate
        .checked_mul(channels as u32)
        .and_then(|v| v.checked_mul(bits_per_sample as u32 / 8))
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "Sample rate byte_rate overflow")
        })?;
    let block_align = channels * (bits_per_sample / 8);
    let data_bytes = num_samples
        .checked_mul(bits_per_sample as u32 / 8)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "Data bytes overflow"))?;
    let file_len = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "File len overflow"))?;

    // RIFF Chunk
    file.write_all(b"RIFF")?;
    file.write_all(&file_len.to_le_bytes())?;
    file.write_all(b"WAVE")?;

    // Format Chunk
    file.write_all(b"fmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&1u16.to_le_bytes())?;
    file.write_all(&channels.to_le_bytes())?;
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&block_align.to_le_bytes())?;
    file.write_all(&bits_per_sample.to_le_bytes())?;

    // Data Chunk
    file.write_all(b"data")?;
    file.write_all(&data_bytes.to_le_bytes())?;

    // Write 16-bit PCM samples with saturation clipping and NaN guard
    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pcm = (clamped * 32767.0) as i16;
        file.write_all(&pcm.to_le_bytes())?;
    }

    file.flush()?;
    Ok(())
}


/// Trims leading and trailing silence/wind artifacts and applies a smooth Hann envelope to eliminate discontinuities.
pub fn clean_utterance_boundaries(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }

    let win_size = ((sample_rate as usize) / 50).max(1); // 20ms frames
    let num_frames = samples.len() / win_size;
    if num_frames < 3 {
        return samples.to_vec();
    }

    // Voice activity energy thresholds (in normalized [-1, 1] range)
    let vad_lead_threshold: f32 = 0.012;
    let vad_trail_threshold: f32 = 0.005; // Lower threshold at tail to protect soft sibilants ('s', 'z', 'th') and breath releases
    let preroll = (sample_rate as usize * 35) / 1000; // 35ms preroll to protect initial consonants
    let postroll = (sample_rate as usize * 150) / 1000; // 150ms postroll to preserve complete phoneme decay

    // 1. Detect first active speech frame
    let mut first_active = None;
    for f in 0..num_frames {
        let slice = &samples[f * win_size..(f + 1) * win_size];
        let mean_abs: f32 = slice.iter().map(|v| v.abs()).sum::<f32>() / (win_size as f32);
        if mean_abs > vad_lead_threshold {
            first_active = Some(f);
            break;
        }
    }

    // 2. Detect last active speech frame
    let mut last_active = None;
    for f in (0..num_frames).rev() {
        let slice = &samples[f * win_size..(f + 1) * win_size];
        let mean_abs: f32 = slice.iter().map(|v| v.abs()).sum::<f32>() / (win_size as f32);
        if mean_abs > vad_trail_threshold {
            last_active = Some(f);
            break;
        }
    }

    let (start_idx, end_idx) = match (first_active, last_active) {
        (Some(first), Some(last)) if first <= last => {
            let s = (first * win_size).saturating_sub(preroll);
            let e = ((last + 1) * win_size + postroll).min(samples.len());
            (s, e)
        }
        _ => (0, samples.len()),
    };

    if start_idx >= end_idx {
        return Vec::new();
    }

    let mut trimmed = samples[start_idx..end_idx].to_vec();

    // 3. Apply smooth Hann fade-in (25ms) and gentle fade-out (50ms) to eliminate clicks and avoid abrupt cutoff
    let fade_in_len = ((sample_rate as usize * 25) / 1000).min(trimmed.len() / 4);
    let fade_out_len = ((sample_rate as usize * 50) / 1000).min(trimmed.len() / 4);
    use std::f32::consts::PI;
    if fade_in_len > 0 {
        for i in 0..fade_in_len {
            let factor = 0.5 * (1.0 - (PI * (i as f32) / (fade_in_len as f32)).cos());
            trimmed[i] *= factor;
        }
    }
    if fade_out_len > 0 {
        for i in 0..fade_out_len {
            let factor = 0.5 * (1.0 - (PI * (i as f32) / (fade_out_len as f32)).cos());
            let end_i = trimmed.len() - 1 - i;
            trimmed[end_i] *= factor;
        }
    }

    trimmed
}

/// Backwards-compatible alias for cleaning speech boundaries
pub fn trim_trailing_silence(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    clean_utterance_boundaries(samples, sample_rate)
}

/// Pure-Rust RIFF/WAVE reader returning mono normalized `f32` samples in `[-1.0, 1.0]` and sample rate.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32), InferenceError> {
    let bytes = std::fs::read(path).map_err(InferenceError::Io)?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(InferenceError::Config(format!(
            "Invalid WAV header in reference audio: {}",
            path.display()
        )));
    }

    let mut pos = 12usize;
    let mut audio_format = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 44100u32;
    let mut bits_per_sample = 16u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let chunk_end = (pos + chunk_size).min(bytes.len());
        if chunk_id == b"fmt " && chunk_size >= 16 {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]).max(1);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            // Support WAVE_FORMAT_EXTENSIBLE (0xFFFE) generated by FFmpeg
            if audio_format == 0xFFFE && chunk_size >= 40 && pos + 26 <= bytes.len() {
                audio_format = u16::from_le_bytes([bytes[pos + 24], bytes[pos + 25]]);
            }
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[pos..chunk_end]);
            break;
        }
        // Chunks are word-aligned in RIFF
        pos = chunk_end + (chunk_size & 1);
    }

    let raw = data_slice.ok_or_else(|| {
        InferenceError::Config(format!(
            "WAV file missing data chunk: {}",
            path.display()
        ))
    })?;

    let ch = channels as usize;
    let bytes_per_sample = ((bits_per_sample as usize) / 8).max(1);
    let frame_stride = ch * bytes_per_sample;
    if frame_stride == 0 {
        return Err(InferenceError::Config("Invalid WAV frame stride".into()));
    }
    let num_frames = raw.len() / frame_stride;
    let mut mono = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let idx = f * frame_stride + c * bytes_per_sample;
            let sample = match (audio_format, bits_per_sample) {
                (1, 16) => {
                    let v = i16::from_le_bytes([raw[idx], raw[idx + 1]]);
                    (v as f32) / 32768.0f32
                }
                (1, 24) => {
                    let b0 = raw[idx] as i32;
                    let b1 = (raw[idx + 1] as i32) << 8;
                    let b2 = ((raw[idx + 2] as i8) as i32) << 16;
                    ((b0 | b1 | b2) as f32) / 8_388_608.0f32
                }
                (1, 32) => {
                    let v = i32::from_le_bytes([raw[idx], raw[idx + 1], raw[idx + 2], raw[idx + 3]]);
                    (v as f32) / 2_147_483_648.0f32
                }
                (3, 32) => f32::from_le_bytes([raw[idx], raw[idx + 1], raw[idx + 2], raw[idx + 3]]),
                (1, 8) => ((raw[idx] as f32) - 128.0f32) / 128.0f32,
                _ => {
                    return Err(InferenceError::Config(format!(
                        "Unsupported WAV encoding (format={}, bits={})",
                        audio_format, bits_per_sample
                    )));
                }
            };
            acc += if sample.is_finite() { sample } else { 0.0 };
        }
        mono.push((acc / (ch as f32)).clamp(-1.0, 1.0));
    }

    Ok((mono, sample_rate))
}

/// Resamples a mono waveform from `src_sr` to `dst_sr` using linear interpolation.
pub fn resample_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    if src_sr == dst_sr {
        return samples.to_vec();
    }
    let out_len = (((samples.len() as u64) * (dst_sr as u64)) / (src_sr as u64)).max(1) as usize;
    let ratio = (src_sr as f64) / (dst_sr as f64);
    let max_idx = samples.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let i0 = (src_pos.floor() as usize).min(max_idx);
        let i1 = (i0 + 1).min(max_idx);
        let frac = (src_pos - (i0 as f64)) as f32;
        out.push(samples[i0] * (1.0 - frac) + samples[i1] * frac);
    }
    out
}

/// Pure-Rust Kaldi 80-bin log-Mel filterbank extractor (`torchaudio.compliance.kaldi.fbank`)
/// with cepstral mean subtraction (`feat = feat - feat.mean(dim=0, keepdim=True)`),
/// matching `inclusionAI/Ming-3.0-tts-0.5B/ming_tts/spkemb_extractor.py`.
pub fn extract_kaldi_fbank_80(samples_16k: &[f32], device: &Device) -> CandleResult<Tensor> {
    const SAMPLE_RATE: f32 = 16000.0;
    const FRAME_LEN: usize = 400; // 25ms @ 16kHz
    const FRAME_SHIFT: usize = 160; // 10ms @ 16kHz
    const N_FFT: usize = 512;
    const NUM_BINS: usize = N_FFT / 2 + 1; // 257
    const NUM_MELS: usize = 80;
    const PREEMPH: f32 = 0.97;

    // Ensure at least 8 frames (1600 samples = 0.1s) so CAM++ 2x subsampling has T_sub >= 4
    let mut padded_buf = Vec::new();
    let wav: &[f32] = if samples_16k.len() < 1600 {
        padded_buf.resize(1600, 0.0f32);
        padded_buf[..samples_16k.len()].copy_from_slice(samples_16k);
        &padded_buf
    } else {
        samples_16k
    };

    let num_frames = 1 + (wav.len() - FRAME_LEN) / FRAME_SHIFT;

    // Povey window: `(0.5 - 0.5 * cos(2*pi*n / (FRAME_LEN - 1))).powf(0.85)`
    let povey: Vec<f32> = (0..FRAME_LEN)
        .map(|n| {
            let a = 2.0 * std::f32::consts::PI * (n as f32) / ((FRAME_LEN - 1) as f32);
            (0.5 - 0.5 * a.cos()).max(0.0).powf(0.85)
        })
        .collect();

    // Kaldi Mel scale: `mel(f) = 1127.0 * ln(1.0 + f / 700.0)`
    let hz_to_mel = |f: f32| -> f32 { 1127.0 * (1.0 + f / 700.0).ln() };
    let low_mel = hz_to_mel(20.0);
    let high_mel = hz_to_mel(SAMPLE_RATE * 0.5); // 8000 Hz
    let mel_step = (high_mel - low_mel) / ((NUM_MELS + 1) as f32);
    let fft_bin_width = SAMPLE_RATE / (N_FFT as f32);

    let bin_mels: Vec<f32> = (0..NUM_BINS)
        .map(|k| hz_to_mel((k as f32) * fft_bin_width))
        .collect();

    let mut mel_banks = vec![vec![0.0f32; NUM_BINS]; NUM_MELS];
    for m in 0..NUM_MELS {
        let left_mel = low_mel + (m as f32) * mel_step;
        let center_mel = low_mel + ((m + 1) as f32) * mel_step;
        let right_mel = low_mel + ((m + 2) as f32) * mel_step;
        for k in 0..NUM_BINS {
            let mel = bin_mels[k];
            if mel > left_mel && mel <= center_mel {
                mel_banks[m][k] = (mel - left_mel) / (center_mel - left_mel);
            } else if mel > center_mel && mel < right_mel {
                mel_banks[m][k] = (right_mel - mel) / (right_mel - center_mel);
            }
        }
    }

    // Precompute radix-2 Cooley-Tukey 512-point FFT twiddle factors
    let mut cos_table = [0.0f32; N_FFT / 2];
    let mut sin_table = [0.0f32; N_FFT / 2];
    for k in 0..(N_FFT / 2) {
        let angle = -2.0 * std::f32::consts::PI * (k as f32) / (N_FFT as f32);
        cos_table[k] = angle.cos();
        sin_table[k] = angle.sin();
    }

    let mut feats = vec![0.0f32; num_frames * NUM_MELS];
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];

    for t in 0..num_frames {
        let start = t * FRAME_SHIFT;
        let frame_slice = &wav[start..start + FRAME_LEN];

        // 1. Remove DC offset
        let dc: f32 = frame_slice.iter().copied().sum::<f32>() / (FRAME_LEN as f32);
        re.fill(0.0);
        im.fill(0.0);

        // 2. Preemphasis (0.97) + Povey window
        let mut prev = frame_slice[0] - dc;
        re[0] = prev * (1.0 - PREEMPH) * povey[0];
        for n in 1..FRAME_LEN {
            let cur = frame_slice[n] - dc;
            re[n] = (cur - PREEMPH * prev) * povey[n];
            prev = cur;
        }

        // 3. Bit-reversal permutation for N_FFT = 512 (9 bits)
        for i in 0..N_FFT {
            let j = i.reverse_bits() >> (usize::BITS - 9);
            if i < j {
                re.swap(i, j);
            }
        }

        // 4. In-place radix-2 FFT
        let mut len = 2usize;
        while len <= N_FFT {
            let half = len / 2;
            let step = N_FFT / len;
            let mut base = 0usize;
            while base < N_FFT {
                for k in 0..half {
                    let tw = k * step;
                    let wr = cos_table[tw];
                    let wi = sin_table[tw];
                    let u_idx = base + k;
                    let v_idx = u_idx + half;
                    let tr = wr * re[v_idx] - wi * im[v_idx];
                    let ti = wr * im[v_idx] + wi * re[v_idx];
                    re[v_idx] = re[u_idx] - tr;
                    im[v_idx] = im[u_idx] - ti;
                    re[u_idx] += tr;
                    im[u_idx] += ti;
                }
                base += len;
            }
            len <<= 1;
        }

        // 5. Power spectrum & 80 Mel bins
        let mut power = [0.0f32; NUM_BINS];
        for k in 0..NUM_BINS {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        for m in 0..NUM_MELS {
            let mut energy = 0.0f32;
            let bank = &mel_banks[m];
            for k in 0..NUM_BINS {
                energy += bank[k] * power[k];
            }
            feats[t * NUM_MELS + m] = energy.max(1.1920929e-7).ln();
        }
    }

    // 6. Cepstral Mean Subtraction (`feat = feat - feat.mean(dim=0, keepdim=True)`)
    for m in 0..NUM_MELS {
        let mut sum = 0.0f32;
        for t in 0..num_frames {
            sum += feats[t * NUM_MELS + m];
        }
        let mean = sum / (num_frames as f32);
        for t in 0..num_frames {
            feats[t * NUM_MELS + m] -= mean;
        }
    }

    Tensor::from_vec(feats, (1, num_frames, NUM_MELS), device)
}

/// Pure-Rust converter that translates upstream `campplus.onnx` (`CAM++` speaker embedding model)
/// into a validated `.safetensors` file (`campplus.safetensors`) with clean PyTorch module paths
/// and zero Python or ONNX Runtime dependencies.
pub fn convert_campplus_onnx_to_safetensors(
    onnx_path: &Path,
    safetensors_path: &Path,
) -> Result<usize, InferenceError> {
    crate::model_store::ModelStore::validate_safetensors_extension(safetensors_path)?;
    let bytes = std::fs::read(onnx_path).map_err(InferenceError::Io)?;

    fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, InferenceError> {
        let mut result = 0u64;
        let mut shift = 0u32;
        while *pos < buf.len() {
            let b = buf[*pos];
            *pos += 1;
            result |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err(InferenceError::Config("Malformed varint in ONNX protobuf".into()));
            }
        }
        Err(InferenceError::Config("Unexpected EOF reading ONNX protobuf".into()))
    }

    fn skip_field(buf: &[u8], pos: &mut usize, wire_type: u64) -> Result<(), InferenceError> {
        match wire_type {
            0 => {
                let _ = read_varint(buf, pos)?;
                Ok(())
            }
            1 => {
                *pos = (*pos + 8).min(buf.len());
                Ok(())
            }
            2 => {
                let len = read_varint(buf, pos)? as usize;
                *pos = (*pos + len).min(buf.len());
                Ok(())
            }
            5 => {
                *pos = (*pos + 4).min(buf.len());
                Ok(())
            }
            _ => Err(InferenceError::Config(format!(
                "Unsupported protobuf wire type {}",
                wire_type
            ))),
        }
    }

    // Locate GraphProto (field 7 of ModelProto)
    let mut pos = 0usize;
    let mut graph_slice: Option<&[u8]> = None;
    while pos < bytes.len() {
        let tag = read_varint(&bytes, &mut pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        if field_num == 7 && wire_type == 2 {
            let len = read_varint(&bytes, &mut pos)? as usize;
            if pos + len <= bytes.len() {
                graph_slice = Some(&bytes[pos..pos + len]);
            }
            break;
        } else {
            skip_field(&bytes, &mut pos, wire_type)?;
        }
    }

    let gbuf = graph_slice.ok_or_else(|| {
        InferenceError::Config("ONNX ModelProto missing GraphProto (field 7)".into())
    })?;

    let mut rename_map: HashMap<String, String> = HashMap::new();
    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();

    let mut gpos = 0usize;
    while gpos < gbuf.len() {
        let tag = read_varint(gbuf, &mut gpos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        if field_num == 1 && wire_type == 2 {
            // NodeProto: extract folded Conv initializer names -> PyTorch path from node.name
            let nlen = read_varint(gbuf, &mut gpos)? as usize;
            let nbuf = &gbuf[gpos..gpos + nlen];
            gpos += nlen;
            let mut npos = 0usize;
            let mut inputs = Vec::new();
            let mut name = String::new();
            let mut op_type = String::new();
            while npos < nbuf.len() {
                let ntag = read_varint(nbuf, &mut npos)?;
                let nf = ntag >> 3;
                let nw = ntag & 7;
                if nf == 1 && nw == 2 {
                    let slen = read_varint(nbuf, &mut npos)? as usize;
                    inputs.push(String::from_utf8_lossy(&nbuf[npos..npos + slen]).into_owned());
                    npos += slen;
                } else if nf == 3 && nw == 2 {
                    let slen = read_varint(nbuf, &mut npos)? as usize;
                    name = String::from_utf8_lossy(&nbuf[npos..npos + slen]).into_owned();
                    npos += slen;
                } else if nf == 4 && nw == 2 {
                    let slen = read_varint(nbuf, &mut npos)? as usize;
                    op_type = String::from_utf8_lossy(&nbuf[npos..npos + slen]).into_owned();
                    npos += slen;
                } else {
                    skip_field(nbuf, &mut npos, nw)?;
                }
            }
            if op_type == "Conv" && name.starts_with('/') && name.ends_with("/Conv") {
                let prefix = name
                    .trim_start_matches('/')
                    .trim_end_matches("/Conv")
                    .replace('/', ".");
                if let Some(w_in) = inputs.get(1) {
                    if w_in.starts_with("onnx::Conv_") {
                        rename_map.insert(w_in.clone(), format!("{}.weight", prefix));
                    }
                }
                if let Some(b_in) = inputs.get(2) {
                    if b_in.starts_with("onnx::Conv_") {
                        rename_map.insert(b_in.clone(), format!("{}.bias", prefix));
                    }
                }
            }
        } else if field_num == 5 && wire_type == 2 {
            // TensorProto initializer
            let tlen = read_varint(gbuf, &mut gpos)? as usize;
            let tbuf = &gbuf[gpos..gpos + tlen];
            gpos += tlen;
            let mut tpos = 0usize;
            let mut dims: Vec<usize> = Vec::new();
            let mut data_type = 0i32;
            let mut name = String::new();
            let mut raw_data: Option<Vec<u8>> = None;
            let mut float_data: Vec<f32> = Vec::new();

            while tpos < tbuf.len() {
                let ttag = read_varint(tbuf, &mut tpos)?;
                let tf = ttag >> 3;
                let tw = ttag & 7;
                match (tf, tw) {
                    (1, 0) => dims.push(read_varint(tbuf, &mut tpos)? as usize),
                    (1, 2) => {
                        let plen = read_varint(tbuf, &mut tpos)? as usize;
                        let pend = tpos + plen;
                        while tpos < pend {
                            dims.push(read_varint(tbuf, &mut tpos)? as usize);
                        }
                    }
                    (2, 0) => data_type = read_varint(tbuf, &mut tpos)? as i32,
                    (4, 5) => {
                        if tpos + 4 <= tbuf.len() {
                            float_data.push(f32::from_le_bytes([
                                tbuf[tpos],
                                tbuf[tpos + 1],
                                tbuf[tpos + 2],
                                tbuf[tpos + 3],
                            ]));
                            tpos += 4;
                        }
                    }
                    (4, 2) => {
                        let plen = read_varint(tbuf, &mut tpos)? as usize;
                        for chunk in tbuf[tpos..tpos + plen].chunks_exact(4) {
                            float_data.push(f32::from_le_bytes([
                                chunk[0], chunk[1], chunk[2], chunk[3],
                            ]));
                        }
                        tpos += plen;
                    }
                    (8, 2) => {
                        let slen = read_varint(tbuf, &mut tpos)? as usize;
                        name = String::from_utf8_lossy(&tbuf[tpos..tpos + slen]).into_owned();
                        tpos += slen;
                    }
                    (9, 2) => {
                        let rlen = read_varint(tbuf, &mut tpos)? as usize;
                        raw_data = Some(tbuf[tpos..tpos + rlen].to_vec());
                        tpos += rlen;
                    }
                    _ => skip_field(tbuf, &mut tpos, tw)?,
                }
            }

            if data_type != 1 {
                return Err(InferenceError::Config(format!(
                    "Unsupported ONNX tensor dtype {} for {}",
                    data_type, name
                )));
            }
            let data_bytes = if let Some(raw) = raw_data {
                raw
            } else {
                float_data.iter().flat_map(|f| f.to_le_bytes()).collect()
            };
            raw_tensors.push((name, dims, data_bytes));
        } else {
            skip_field(gbuf, &mut gpos, wire_type)?;
        }
    }

    if raw_tensors.is_empty() {
        return Err(InferenceError::Config(
            "No initializers found in ONNX graph".into(),
        ));
    }

    // Apply clean PyTorch names to folded Conv weights
    let mut renamed: Vec<(String, Vec<usize>, Vec<u8>)> = raw_tensors
        .into_iter()
        .map(|(orig_name, shape, data)| {
            let clean_name = rename_map.get(&orig_name).cloned().unwrap_or(orig_name);
            (clean_name, shape, data)
        })
        .collect();

    // Ensure `xvector.dense.nonlinear.batchnorm.{weight,bias}` (affine=False defaults: 1.0 and 0.0) are included
    let has_dense_bn_mean = renamed
        .iter()
        .any(|(n, _, _)| n == "xvector.dense.nonlinear.batchnorm.running_mean");
    let has_dense_bn_weight = renamed
        .iter()
        .any(|(n, _, _)| n == "xvector.dense.nonlinear.batchnorm.weight");
    if has_dense_bn_mean && !has_dense_bn_weight {
        let ones_bytes: Vec<u8> = vec![1.0f32; 192]
            .into_iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let zeros_bytes: Vec<u8> = vec![0.0f32; 192]
            .into_iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        renamed.push((
            "xvector.dense.nonlinear.batchnorm.weight".to_string(),
            vec![192],
            ones_bytes,
        ));
        renamed.push((
            "xvector.dense.nonlinear.batchnorm.bias".to_string(),
            vec![192],
            zeros_bytes,
        ));
    }

    let count = renamed.len();
    let mut views: HashMap<String, TensorView<'_>> = HashMap::with_capacity(count);
    for (name, shape, bytes) in &renamed {
        let view = TensorView::new(SafeDtype::F32, shape.clone(), bytes.as_slice()).map_err(|e| {
            InferenceError::Config(format!("SafeTensors view error on {}: {}", name, e))
        })?;
        views.insert(name.clone(), view);
    }

    if let Some(parent) = safetensors_path.parent() {
        std::fs::create_dir_all(parent).map_err(InferenceError::Io)?;
    }
    let serialized = serialize(&views, None)
        .map_err(|e| InferenceError::Config(format!("SafeTensors serialize error: {}", e)))?;
    std::fs::write(safetensors_path, serialized).map_err(InferenceError::Io)?;
    crate::model_store::ModelStore::validate_safetensors_binary_header(safetensors_path)?;

    Ok(count)
}


fn extract_room_tone_snippet(chunks: &[(Vec<f32>, bool)], sample_rate: u32) -> Vec<f32> {
    let win_len = ((sample_rate as usize * 40) / 1000).max(256);
    let step = (win_len / 2).max(128);
    let mut best_rms = f32::INFINITY;
    let mut best_slice: Option<&[f32]> = None;

    for (samples, _) in chunks {
        if samples.len() < win_len {
            continue;
        }
        // Skip the very first/last 60ms where Hann boundary fades taper to 0.0
        let margin = ((sample_rate as usize * 60) / 1000).min(samples.len() / 4);
        let search_end = samples.len().saturating_sub(margin + win_len);
        let mut pos = margin;
        while pos <= search_end {
            let slice = &samples[pos..pos + win_len];
            let rms = (slice.iter().map(|v| v * v).sum::<f32>() / win_len as f32).sqrt();
            // Quiet room tone window: above near-zero digital silence, below active speech (-42 dBFS)
            if rms > 1.5e-4 && rms < 0.008 && rms < best_rms {
                best_rms = rms;
                best_slice = Some(slice);
            }
            pos += step;
        }
    }

    if let Some(slice) = best_slice {
        slice.to_vec()
    } else {
        // Ultra-quiet natural floor fallback (-68 dBFS deterministic white micro-dither) so
        // there is never a harsh digital zero gate drop even on completely sterile studio voices.
        let mut out = Vec::with_capacity(win_len);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..win_len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            out.push(u * 0.0004);
        }
        out
    }
}

/// Stitches multi-utterance chunks with a seamless ping-pong room-tone bed crossfaded under each
/// chunk's boundary ramps, eliminating audible dead-zero noise-gate dropouts between sentences.
pub fn stitch_utterance_chunks(chunks: &[(Vec<f32>, bool)], sample_rate: u32) -> Vec<f32> {
    if chunks.is_empty() {
        return Vec::new();
    }
    if chunks.len() == 1 {
        return chunks[0].0.clone();
    }

    let room_tone = extract_room_tone_snippet(chunks, sample_rate);
    let rt_len = room_tone.len().max(1);
    let fade_out_len = (sample_rate as usize * 50) / 1000;
    let fade_in_len = (sample_rate as usize * 25) / 1000;

    // Helper: ping-pong index into `room_tone` for click-free arbitrary-length ambient bed
    let rt_sample = |idx: usize| -> f32 {
        if rt_len <= 1 {
            return room_tone.first().copied().unwrap_or(0.0);
        }
        let period = (rt_len - 1) * 2;
        let p = idx % period;
        if p < rt_len {
            room_tone[p]
        } else {
            room_tone[period - p]
        }
    };

    let mut out = Vec::new();
    let mut rt_cursor = 0usize;

    for (idx, (samples, is_para_end)) in chunks.iter().enumerate() {
        let chunk_start = out.len();
        out.extend_from_slice(samples);

        // Blend room-tone underneath the incoming 25ms Hann fade-in of chunks after the first
        if idx > 0 {
            let blend_in = fade_in_len.min(samples.len() / 4);
            for i in 0..blend_in {
                let ramp = 0.5 * (1.0 - (std::f32::consts::PI * (i as f32) / (blend_in as f32)).cos());
                out[chunk_start + i] += rt_sample(rt_cursor) * (1.0 - ramp);
                rt_cursor += 1;
            }
        }

        if idx + 1 < chunks.len() {
            // Blend room-tone underneath the outgoing 50ms Hann fade-out of the current chunk
            let blend_out = fade_out_len.min(samples.len() / 4);
            let out_len = out.len();
            for i in 0..blend_out {
                let ramp = 0.5 * (1.0 - (std::f32::consts::PI * (i as f32) / (blend_out as f32)).cos());
                let pos = out_len - blend_out + i;
                out[pos] += rt_sample(rt_cursor) * ramp;
                rt_cursor += 1;
            }

            // Fill brief natural pause with continuous room tone (75ms sentence / 360ms paragraph)
            let pause_duration = if *is_para_end { 0.36 } else { 0.075 };
            let pause_samples = (sample_rate as f32 * pause_duration) as usize;
            out.reserve(pause_samples);
            for _ in 0..pause_samples {
                out.push(rt_sample(rt_cursor));
                rt_cursor += 1;
            }
        }
    }

    out
}
