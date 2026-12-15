# Example: *D-Minor Cinematic Symphony* (Pure-Rust Orchestral Score)

This folder contains a **60-second, 48 kHz stereo orchestral film score** generated **100% locally in pure Rust + CUDA** via RTI's `rti_generate_music` MCP tool using **[ACE Music V1 Flash](https://acemusic.ai)** (`ace-music-v1-flash.safetensors`) — zero Python, zero cloud audio APIs, strictly `.safetensors` weights.

- **Listen to the track:** [`d_minor_symphony.mp3`](d_minor_symphony.mp3) *(320 kbps 48 kHz stereo MP3 encoded from the lossless 48 kHz PCM master)*

![48 kHz Stereo Spectrogram — D-Minor Cinematic Symphony](spectrogram.png)

---

## How We Made It

Generated in a single MCP tool call to `rti_generate_music`:

```json
{
  "model": "ace-music-v1-flash.safetensors",
  "prompt": "Sweeping cinematic symphony orchestra in D minor, lush legato strings, expressive solo cello melody, warm French horns, delicate harp arpeggios, resonant timpani swells, concert hall acoustics, emotional film score",
  "duration_sec": 60,
  "bpm": 76,
  "keyscale": "D minor",
  "timesignature": "4/4",
  "seed": 7741
}
```

### Pure-Rust 3-Stage Pipeline (`ace-music-v1-flash.safetensors`)
1. **Stage 1 — Looped Qwen3.5-2B LM:** Autoregressively composes 25 Hz musical structure tokens (`1,500` tokens for 60s) with orthogonal state injection (`orthoinj`, loop depth 2) and frequency-powered window repetition penalty (`penalty=1.2, window=50`).
2. **Stage 2 — Bidirectional `FlowText2Music` DiT:** Dual Qwen3.5-0.6B prompt/lyric encoders + 24-layer bidirectional Gated DeltaNet / Full-Attention DiT with 16-NFE Adams-Bashforth (`AB3`) flow-matching across streaming 768-frame windows.
3. **Stage 3 — `EAR_VAE2` Spectral Decoder + Pure-Rust iSTFT:** 181M-parameter 2D spectral decoder with folded `SnakeBeta` activations, time-tiled `7×7` output convolution, and a zero-dependency 4096-pt radix-2 Cooley-Tukey centered Hann iSTFT producing 48 kHz stereo PCM (`-17.8 dB` RMS, `-0.18 dB` peak).
