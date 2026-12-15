use crate::inference::AudioGenerationRequest;

/// Pinned special token IDs from `prompt_contract.py` (`DENSE_TOKEN_IDS`)
pub const TOKEN_ENDOFTEXT: u32 = 151643;
pub const TOKEN_IM_START: u32 = 151644;
pub const TOKEN_IM_END: u32 = 151645;
pub const TOKEN_VISION_START: u32 = 151652;
pub const TOKEN_VISION_END: u32 = 151653;
pub const TOKEN_VISION_PAD: u32 = 151654;
pub const TOKEN_AUDIO_PATCH: u32 = 151705;
pub const TOKEN_AUDIO_START: u32 = 151706;


/// Paralinguistic tag processor for Ming-3.0 TTS
pub struct ParalinguisticProcessor;

impl ParalinguisticProcessor {
    pub const SUPPORTED_TAGS: &'static [&'static str] = &[
        "[laughter]",
        "[laugh]",
        "[Laughter]",
        "[sigh]",
        "[Sigh]",
        "[breath]",
        "[breathing]",
        "[Breathing]",
        "[cough]",
        "[Cough]",
        "[hesitation]",
        "[uhm]",
        "[Uhm]",
        "[whisper]",
        "[gasp]",
        "[Surprise-ah]",
        "[Surprise-oh]",
        "[Dissatisfaction-hnn]",
        "[Confirmation-en]",
        "[Question-ei]",
        "[Question-ah]",
        "[Question-en]",
        "[Question-oh]",
        "[Question-huh]",
        "[snicker]",
        "[throat-clearing]",
        "[applause]",
        "[cheering]",
        "[pause]",
        "[emphasis]",
        "[singing]",
    ];

    /// Single-pass left-to-right parser producing monotonic byte indices and stripped text
    pub fn parse_controls(text: &str) -> (String, Vec<(usize, &'static str)>) {
        let mut clean_text = String::with_capacity(text.len());
        let mut found_tags = Vec::new();
        let mut idx = 0;
        while idx < text.len() {
            let rem = &text[idx..];
            if let Some(&tag) = Self::SUPPORTED_TAGS.iter().find(|&&t| rem.starts_with(t)) {
                found_tags.push((clean_text.len(), tag));
                clean_text.push(' ');
                idx += tag.len();
            } else if let Some(ch) = rem.chars().next() {
                clean_text.push(ch);
                idx += ch.len_utf8();
            } else {
                break;
            }
        }
        (clean_text, found_tags)
    }

    /// Maps user-friendly paralinguistic tags (e.g. `[laugh]`, `[laughter]`, `[sigh]`) to the exact
    /// canonical inline strings trained into `Ming-3.0-tts-0.5B` (`frontend/toolkit.py:PARALINGUISTIC_TAGS`).
    pub fn normalize_for_model(text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 16);
        let mut idx = 0;
        while idx < text.len() {
            let rem = &text[idx..];
            if let Some(&tag) = Self::SUPPORTED_TAGS.iter().find(|&&t| rem.starts_with(t)) {
                let canonical = match tag {
                    "[laughter]" | "[laugh]" | "[Laughter]" | "[snicker]" => "[Laughter]",
                    "[sigh]" | "[Sigh]" => "[Sigh]",
                    "[breath]" | "[breathing]" | "[Breathing]" => "[Breathing]",
                    "[cough]" | "[Cough]" | "[throat-clearing]" => "[Cough]",
                    "[hesitation]" | "[uhm]" | "[Uhm]" | "[pause]" => "[Uhm]",
                    "[gasp]" | "[Surprise-ah]" => "[Surprise-ah]",
                    "[Surprise-oh]" => "[Surprise-oh]",
                    "[Dissatisfaction-hnn]" => "[Dissatisfaction-hnn]",
                    "[Confirmation-en]" => "[Confirmation-en]",
                    "[Question-ei]" => "[Question-ei]",
                    "[Question-ah]" => "[Question-ah]",
                    "[Question-en]" => "[Question-en]",
                    "[Question-oh]" => "[Question-oh]",
                    "[Question-huh]" => "[Question-huh]",
                    _ => "",
                };
                out.push_str(canonical);
                idx += tag.len();
            } else if let Some(ch) = rem.chars().next() {
                out.push(ch);
                idx += ch.len_utf8();
            } else {
                break;
            }
        }
        out
    }
}

/// Applies HuggingFace Qwen2 half-split Rotary Position Embeddings (RoPE) with position offset

/// An utterance with paragraph termination metadata for cadenced speech synthesis
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpokenUtterance {
    pub text: String,
    pub is_paragraph_end: bool,
}

/// Extracts normalized lowercase alphanumeric word tokens from text, skipping inline `[Tag]` tokens.
fn normalized_content_words(text: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(text.len());
    let mut in_tag = false;
    for ch in text.chars() {
        if ch == '[' {
            in_tag = true;
            cleaned.push(' ');
        } else if ch == ']' {
            in_tag = false;
            cleaned.push(' ');
        } else if !in_tag {
            if ch.is_alphanumeric() || ch == '\'' {
                for lc in ch.to_lowercase() {
                    cleaned.push(lc);
                }
            } else {
                cleaned.push(' ');
            }
        }
    }
    cleaned
        .split_whitespace()
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Detects adjacent repeated phrases across a sentence boundary (e.g. `"very great."` followed by
/// `"[Breathing] VERY great."`). Separating such rhetorical repetitions into consecutive utterances
/// prevents Qwen2.5 autoregressive attention from collapsing and skipping the repeated phrase.
fn sentences_share_boundary_repeat(prev: &str, next: &str) -> bool {
    let prev_words = normalized_content_words(prev);
    let next_words = normalized_content_words(next);
    if prev_words.len() < 2 || next_words.len() < 2 {
        return false;
    }
    // Check 2-word exact boundary echo (e.g. `... very great` | `[Breathing] very great ...`)
    if prev_words[prev_words.len() - 2..] == next_words[..2] {
        return true;
    }
    // Check if the next sentence starts with a 2-word bigram that appeared in the last 4 words of prev
    let tail_start = prev_words.len().saturating_sub(4);
    let prev_tail = &prev_words[tail_start..];
    prev_tail.windows(2).any(|w| w == &next_words[..2])
}

/// Intelligently partitions a long text or script into spoken utterances for continuous long-form synthesis.
pub fn split_into_utterances(text: &str) -> Vec<SpokenUtterance> {
    const MAX_UTTERANCE_WORDS: usize = 30;
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }

    // Step 1: Extract paragraphs (separated by blank lines) and split each paragraph into sentences
    let mut sentences: Vec<(String, bool)> = Vec::new();
    let mut current = String::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            if !current.trim().is_empty() {
                sentences.push((current.trim().to_string(), true));
                current.clear();
            } else if let Some(last) = sentences.last_mut() {
                last.1 = true;
            }
            continue;
        }

        let chars: Vec<char> = line.chars().collect();
        let mut idx = 0;
        let mut in_tag = false;

        while idx < chars.len() {
            let ch = chars[idx];
            if ch == '[' {
                in_tag = true;
            } else if ch == ']' {
                in_tag = false;
            }

            current.push(ch);

            // Check if sentence boundary: terminal punctuation followed by space/quote/end-of-line
            if !in_tag && (ch == '.' || ch == '!' || ch == '?' || ch == ';') {
                let next_is_boundary = idx + 1 >= chars.len()
                    || chars[idx + 1].is_whitespace()
                    || chars[idx + 1] == '"'
                    || chars[idx + 1] == '\''
                    || chars[idx + 1] == ')'
                    || chars[idx + 1] == '”';
                if next_is_boundary {
                    let mut lookahead = idx + 1;
                    while lookahead < chars.len()
                        && (chars[lookahead] == '"'
                            || chars[lookahead] == '\''
                            || chars[lookahead] == '”'
                            || chars[lookahead] == ')')
                    {
                        current.push(chars[lookahead]);
                        idx = lookahead;
                        lookahead += 1;
                    }

                    if !current.trim().is_empty() {
                        sentences.push((current.trim().to_string(), false));
                        current.clear();
                    }
                }
            }
            idx += 1;
        }

        if !current.trim().is_empty() {
            current.push(' ');
        }
    }

    if !current.trim().is_empty() {
        sentences.push((current.trim().to_string(), true));
    } else if let Some(last) = sentences.last_mut() {
        last.1 = true;
    }

    // Step 2: Pack consecutive sentences within the same paragraph up to MAX_UTTERANCE_WORDS
    // so short/medium clips synthesize in one continuous pass without artificial splice gaps.
    let mut raw_utterances: Vec<(String, bool)> = Vec::new();
    let mut buf = String::new();
    let mut buf_words = 0usize;

    for (sent, is_para_end) in sentences {
        let sent_words = sent.split_whitespace().count();
        if buf_words > 0
            && (buf_words + sent_words > MAX_UTTERANCE_WORDS
                || sentences_share_boundary_repeat(&buf, &sent))
        {
            raw_utterances.push((buf.trim().to_string(), false));
            buf.clear();
            buf_words = 0;
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(&sent);
        buf_words += sent_words;

        if is_para_end {
            raw_utterances.push((buf.trim().to_string(), true));
            buf.clear();
            buf_words = 0;
        }
    }
    if !buf.trim().is_empty() {
        raw_utterances.push((buf.trim().to_string(), true));
    }

    // Step 3: If any single sentence is excessively long (> 35 words), split on clause boundaries
    // to strictly prevent decoding steps exceeding model limits.
    let mut final_utterances = Vec::with_capacity(raw_utterances.len());
    for (u, is_para_end) in raw_utterances {
        let words: Vec<&str> = u.split_whitespace().collect();
        if words.len() > 35 {
            let mut sub = Vec::new();
            let mut cur_sub = String::new();
            for word in &words {
                cur_sub.push_str(word);
                cur_sub.push(' ');
                let is_clause_boundary = word.ends_with(',')
                    || word.ends_with(':')
                    || word.ends_with("--")
                    || word.ends_with('—');
                if is_clause_boundary && cur_sub.split_whitespace().count() >= 10 {
                    sub.push(cur_sub.trim().to_string());
                    cur_sub.clear();
                }
            }
            if !cur_sub.trim().is_empty() {
                sub.push(cur_sub.trim().to_string());
            }
            if sub.len() > 1 {
                let sub_count = sub.len();
                for (s_idx, s_text) in sub.into_iter().enumerate() {
                    let end_of_para = (s_idx == sub_count - 1) && is_para_end;
                    final_utterances.push(SpokenUtterance {
                        text: s_text,
                        is_paragraph_end: end_of_para,
                    });
                }
            } else {
                final_utterances.push(SpokenUtterance {
                    text: u,
                    is_paragraph_end: is_para_end,
                });
            }
        } else {
            final_utterances.push(SpokenUtterance {
                text: u,
                is_paragraph_end: is_para_end,
            });
        }
    }

    if final_utterances.is_empty() && !text.is_empty() {
        final_utterances.push(SpokenUtterance {
            text: text.to_string(),
            is_paragraph_end: true,
        });
    }

    final_utterances
}


/// Builds an FFmpeg atempo filter string for Method 1 pitch-preserving time stretching.
/// Each atempo filter in FFmpeg strictly accepts factors in [0.5, 2.0].
/// Speeds in [0.25, 0.5) are split into two stages: `atempo=0.5,atempo={speed/0.5}`.
/// Normalizes a speech speed control (`speech_speed` string or `BASIC_ATTRIBUTE_VALUES`)
/// to the exact `Ming-3.0-tts-0.5B` `"语速"` token (`"慢速"`, `"中速"`, `"快速"`).
pub fn normalize_ming_speed(raw: Option<&str>) -> Option<&'static str> {
    let val = raw?.trim().to_ascii_lowercase();
    if val.is_empty() {
        return None;
    }
    match val.as_str() {
        "slow" | "very_slow" | "slower" | "慢" | "慢速" | "较慢" => Some("慢速"),
        "medium" | "normal" | "default" | "中" | "中速" => Some("中速"),
        "fast" | "very_fast" | "faster" | "快" | "快速" | "较快" => Some("快速"),
        _ => None,
    }
}

/// Normalizes a pitch control (`speech_pitch` string or numeric `pitch`)
/// to the exact `Ming-3.0-tts-0.5B` `"基频"` token (`"低"`, `"中"`, `"高"`).
pub fn normalize_ming_pitch(raw: Option<&str>, numeric: Option<f32>) -> Option<&'static str> {
    if let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) {
        return match s.to_ascii_lowercase().as_str() {
            "low" | "deep" | "低" => Some("低"),
            "medium" | "normal" | "mid" | "中" => Some("中"),
            "high" | "高" => Some("高"),
            _ => None,
        };
    }
    let p = numeric?;
    if !p.is_finite() {
        return None;
    }
    if p < 0.92 {
        Some("低")
    } else if p > 1.08 {
        Some("高")
    } else {
        Some("中")
    }
}

/// Normalizes a volume control to the exact `Ming-3.0-tts-0.5B` `"音量"` token (`"低"`, `"中"`, `"高"`).
pub fn normalize_ming_volume(raw: Option<&str>) -> Option<&'static str> {
    let val = raw?.trim().to_ascii_lowercase();
    if val.is_empty() {
        return None;
    }
    match val.as_str() {
        "low" | "quiet" | "soft" | "低" => Some("低"),
        "medium" | "normal" | "mid" | "中" => Some("中"),
        "high" | "loud" | "高" => Some("高"),
        _ => None,
    }
}

/// Normalizes common English emotion names to `Ming-3.0-tts-0.5B` labels while preserving custom strings.
pub fn normalize_ming_emotion(raw: Option<&str>) -> Option<String> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mapped = match trimmed.to_ascii_lowercase().as_str() {
        "happy" | "joy" | "joyful" | "cheerful" | "excited" => "开心",
        "sad" | "sorrow" | "melancholy" => "悲伤",
        "angry" | "anger" | "furious" => "生气",
        "surprised" | "surprise" | "shocked" => "惊讶",
        "fear" | "fearful" | "scared" | "afraid" => "害怕",
        "disgust" | "disgusted" => "厌恶",
        "neutral" | "calm" | "flat" => "平静",
        _ => trimmed,
    };
    Some(mapped.to_string())
}

fn json_opt_str(val: Option<&str>) -> String {
    match val {
        Some(s) if !s.trim().is_empty() => {
            serde_json::to_string(s.trim()).unwrap_or_else(|_| "null".to_string())
        }
        _ => "null".to_string(),
    }
}

/// Builds the exact `Ming-3.0-tts-0.5B` assistant instruction caption (`prompt_contract.py` / `tts_tasks.py`)
/// with pinned key ordering and JSON-safe escaping. Supports structured prosody controls (`"语速"`,
/// `"基频"`, `"音量"`, `"情感"`, `"风格"`) both with zero-shot reference audio (`"IP": null`) and with
/// built-in IP voices (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`, `US_Stella`).
pub fn build_ming_instruction_caption(
    req: &AudioGenerationRequest,
    has_reference_audio: bool,
) -> String {
    let built_in_ips = ["US_Emma", "US_James", "UK_George", "UK_Charlotte", "US_Stella"];

    let speed_tag = normalize_ming_speed(req.speech_speed.as_deref());
    let pitch_tag = normalize_ming_pitch(req.speech_pitch.as_deref(), req.pitch);
    let volume_tag = normalize_ming_volume(req.volume.as_deref());
    let emotion_tag = normalize_ming_emotion(req.emotion.as_deref());
    let explicit_style = req
        .style
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let desc_trimmed = req
        .voice_description
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // Raw pre-formatted Ming JSON override if caller explicitly supplies a valid `{"audio_sequence": ...}` JSON string
    if let Some(desc) = desc_trimmed {
        if desc.starts_with('{') && desc.contains("\"audio_sequence\"") {
            if serde_json::from_str::<serde_json::Value>(desc).is_ok() {
                return desc.to_string();
            }
        }
    }

    let has_structured_prosody = speed_tag.is_some()
        || pitch_tag.is_some()
        || volume_tag.is_some()
        || emotion_tag.is_some()
        || explicit_style.is_some();

    let matched_ip: Option<&str> = if has_reference_audio {
        None
    } else if let Some(ref vid) = req.voice_id {
        built_in_ips
            .iter()
            .copied()
            .find(|&ip| ip.eq_ignore_ascii_case(vid.trim()))
    } else {
        None
    };

    // Director Mode (free-form natural-language voice design) when no reference audio,
    // no built-in IP voice, and no structured prosody fields are requested.
    if !has_reference_audio && matched_ip.is_none() && !has_structured_prosody {
        if let Some(desc) = desc_trimmed {
            return desc.to_string();
        }
    }

    // When reference audio or structured prosody is active, fold any free-form `voice_description`
    // into `"风格"` if no explicit `style` was provided, while keeping `"IP": null` for cloning.
    let style_val = explicit_style.or(desc_trimmed);
    let ip_val = if has_reference_audio {
        None
    } else {
        Some(matched_ip.unwrap_or("US_James"))
    };

    format!(
        "{{\"audio_sequence\": [{{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": null, \"风格\": {}, \"语速\": {}, \"基频\": {}, \"音量\": {}, \"情感\": {}, \"BGM\": {{\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}}, \"IP\": {}}}]}}",
        json_opt_str(style_val),
        json_opt_str(speed_tag),
        json_opt_str(pitch_tag),
        json_opt_str(volume_tag),
        json_opt_str(emotion_tag.as_deref()),
        json_opt_str(ip_val),
    )
}

/// Speeds in (2.0, 4.0] are split into two stages: `atempo=2.0,atempo={speed/2.0}`.
/// Speeds outside [0.25, 4.0] or non-finite values return None.
pub fn build_atempo_filter_string(speed: f32) -> Option<String> {
    if !speed.is_finite() || (speed - 1.0).abs() <= 0.01 || speed < 0.25 || speed > 4.0 {
        return None;
    }
    if (0.5..=2.0).contains(&speed) {
        Some(format!("atempo={:.3}", speed))
    } else if speed < 0.5 {
        Some(format!("atempo=0.5,atempo={:.3}", speed / 0.5))
    } else {
        Some(format!("atempo=2.0,atempo={:.3}", speed / 2.0))
    }
}

