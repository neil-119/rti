//! Pure Rust SentencePiece Tokenizer for Wan 2.1 / UMT5.
//! Loads `spiece.model` directly with zero external protobuf or Python dependencies.

use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct WanTokenizer {
    piece_to_id: HashMap<String, u32>,
    id_to_piece: Vec<String>,
    scores: Vec<f32>,
}

fn read_varint(data: &[u8], offset: &mut usize) -> u64 {
    let mut result = 0u64;
    let mut shift = 0;
    while *offset < data.len() {
        let byte = data[*offset];
        *offset += 1;
        result |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            break;
        }
        shift += 7;
    }
    result
}

impl WanTokenizer {
    /// Loads the SentencePiece model from `spiece.model`
    pub fn load<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let mut offset = 0;
        let mut piece_to_id = HashMap::with_capacity(256000);
        let mut id_to_piece = Vec::with_capacity(256000);
        let mut scores = Vec::with_capacity(256000);

        while offset < bytes.len() {
            let tag = read_varint(&bytes, &mut offset);
            if tag == 0 {
                break;
            }
            let field_num = tag >> 3;
            let wire_type = tag & 0x7;
            if field_num == 1 && wire_type == 2 {
                let len = read_varint(&bytes, &mut offset) as usize;
                let end = (offset + len).min(bytes.len());
                let sub_data = &bytes[offset..end];
                offset = end;

                let mut sub_offset = 0;
                let mut piece_str = String::new();
                let mut piece_score = 0.0f32;

                while sub_offset < sub_data.len() {
                    let s_tag = read_varint(sub_data, &mut sub_offset);
                    let s_field = s_tag >> 3;
                    let s_wire = s_tag & 0x7;
                    match (s_field, s_wire) {
                        (1, 2) => {
                            let s_len = read_varint(sub_data, &mut sub_offset) as usize;
                            let s_end = (sub_offset + s_len).min(sub_data.len());
                            piece_str = String::from_utf8_lossy(&sub_data[sub_offset..s_end]).to_string();
                            sub_offset = s_end;
                        }
                        (2, 5) => {
                            if sub_offset + 4 <= sub_data.len() {
                                let mut buf = [0u8; 4];
                                buf.copy_from_slice(&sub_data[sub_offset..sub_offset + 4]);
                                piece_score = f32::from_le_bytes(buf);
                                sub_offset += 4;
                            }
                        }
                        (_, 0) => {
                            read_varint(sub_data, &mut sub_offset);
                        }
                        (_, 2) => {
                            let s_len = read_varint(sub_data, &mut sub_offset) as usize;
                            sub_offset = (sub_offset + s_len).min(sub_data.len());
                        }
                        (_, 5) => {
                            sub_offset += 4;
                        }
                        _ => break,
                    }
                }
                let id = id_to_piece.len() as u32;
                piece_to_id.insert(piece_str.clone(), id);
                id_to_piece.push(piece_str);
                scores.push(piece_score);
            } else {
                match wire_type {
                    0 => { read_varint(&bytes, &mut offset); }
                    2 => {
                        let len = read_varint(&bytes, &mut offset) as usize;
                        offset = (offset + len).min(bytes.len());
                    }
                    5 => { offset += 4; }
                    _ => break,
                }
            }
        }

        Ok(Self {
            piece_to_id,
            id_to_piece,
            scores,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    /// Tokenizes input prompt into token IDs using exact SentencePiece unigram Viterbi segmentation
    pub fn encode(&self, text: &str, max_length: usize) -> Vec<u32> {
        // Replace spaces with U+2581 ('▁') and prefix with U+2581
        let normalized = format!("\u{2581}{}", text.replace(' ', "\u{2581}"));
        let chars: Vec<char> = normalized.chars().collect();
        let n = chars.len();
        if n == 0 {
            return vec![1]; // </s>
        }

        // DP Viterbi: dp[i] = (best_score, best_prev_idx, token_id)
        let mut dp = vec![(-f32::INFINITY, 0usize, 0u32); n + 1];
        dp[0] = (0.0, 0, 0);

        for i in 0..n {
            if dp[i].0 == -f32::INFINITY {
                continue;
            }
            let mut curr = String::new();
            for j in i..(i + 16).min(n) {
                curr.push(chars[j]);
                if let Some(&id) = self.piece_to_id.get(&curr) {
                    let score = dp[i].0 + self.scores[id as usize];
                    if score > dp[j + 1].0 {
                        dp[j + 1] = (score, i, id);
                    }
                }
            }
            // Fallback for single char if no match
            if dp[i + 1].0 == -f32::INFINITY {
                let unk_id = 3u32; // <unk>
                let unk_score = dp[i].0 - 100.0;
                dp[i + 1] = (unk_score, i, unk_id);
            }
        }

        // Backtrack
        let mut tokens = Vec::new();
        let mut curr = n;
        while curr > 0 {
            let (_, prev, id) = dp[curr];
            tokens.push(id);
            curr = prev;
        }
        tokens.reverse();

        // Append EOS (1 = </s>)
        tokens.push(1);

        // Truncate if longer than max_length
        if tokens.len() > max_length {
            tokens.truncate(max_length);
            tokens[max_length - 1] = 1; // ensure ends with EOS
        }

        tokens
    }
}
