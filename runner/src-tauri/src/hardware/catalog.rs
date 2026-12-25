use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::probe::SystemSpecs;
use crate::inference::ffmpeg::resolve_repo_relative_dir;
use crate::model_store::ModelStore;

const CATALOG_JSON: &str = include_str!("catalog.json");

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModelQuant {
    pub quant_id: String,
    pub filename: String,
    pub huggingface_repo: String,
    pub huggingface_path: String,
    pub download_url: String,
    pub precision: String,
    pub size_gb: f64,
    pub min_vram_gb: f64,
    pub is_compatible: bool,
    pub is_downloaded: bool,
    pub download_progress: Option<f64>,
    pub recommended_for: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModelDescriptor {
    pub id: String,
    pub name: String,
    pub modality: String,
    pub author: String,
    pub description: String,
    #[serde(default)]
    pub is_preferred: bool,
    pub quants: Vec<ModelQuant>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct PeerRunnerRole {
    pub runner_id: String,
    pub runner_name: String,
    pub gpu_name: String,
    pub vram_gb: f64,
    pub assigned_modalities: Vec<String>,
    pub active_models: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModelCatalogResponse {
    pub specs: SystemSpecs,
    pub models: Vec<ModelDescriptor>,
    pub peer_runners: Vec<PeerRunnerRole>,
    pub pool_summary: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct AutoRecommendation {
    pub strategy: String,
    pub title: String,
    pub description: String,
    pub selected_models: Vec<SelectedModelPlan>,
    pub total_vram_required_gb: f64,
    pub fits_in_vram: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SelectedModelPlan {
    pub model_id: String,
    pub model_name: String,
    pub modality: String,
    pub quant_id: String,
    pub filename: String,
    pub precision: String,
    pub size_gb: f64,
    pub download_url: String,
    #[serde(default)]
    pub is_downloaded: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct AutoDownloadPlan {
    pub family: String,
    pub fast_prototyping_quant: ModelQuant,
    pub studio_quality_quant: ModelQuant,
    pub companion_files: Vec<ModelQuant>,
    pub explanation: String,
}

#[derive(Deserialize)]
struct CatalogModelSpec {
    id: String,
    name: String,
    modality: String,
    author: String,
    description: String,
    #[serde(default)]
    is_preferred: bool,
    quants: Vec<CatalogQuantSpec>,
}

#[derive(Deserialize)]
struct CatalogQuantSpec {
    quant_id: String,
    filename: String,
    huggingface_repo: String,
    huggingface_path: String,
    download_url: String,
    precision: String,
    size_gb: f64,
    min_vram_gb: f64,
    min_ram_gb: Option<f64>,
    #[serde(default)]
    always_compatible: bool,
    recommended_for: Option<String>,
    #[serde(default)]
    storage_check_ids: Vec<String>,
    #[serde(default)]
    always_not_downloaded: bool,
}

/// Returns the managed models directory under the active enclave root.
pub fn get_models_directory(enclave_dir: &Path) -> PathBuf {
    let dir = enclave_dir.join("models");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Canonical storage subdirectory for model families that share base/companion weights on disk.
pub fn canonical_storage_model_id(model_id: &str) -> &str {
    match model_id {
        "minimax-h3-pi-2step-dwd"
        | "minimax-h3-pi-4step-dwd"
        | "minimax-h3-ref2va-turbo-4step"
        | "minimax-h3-ref2va-turbo-8step" => "minimax-h3",
        "ace-music-v1-flash" | "ace-music-v1-flash.safetensors" | "acemusic-flash" => {
            "ace-music-v1-flash"
        }
        "ace-step-1.5-turbo" | "ace-step-1.5-turbo.safetensors" | "acestep-v15-turbo" => {
            "ace-step-1.5"
        }
        m if m.starts_with("seedvr2") => "seedvr2",
        m if m.starts_with("span")
            || m.contains("spanimation")
            || m.contains("anisd")
            || m.contains("animesharp")
            || m.contains("rcan") => "span",
        other => other,
    }
}

fn check_model_downloaded(model_id: &str, filename: &str, models_dir: &Path) -> bool {
    let storage_id = canonical_storage_model_id(model_id);
    if ModelStore::sanitize_model_id(storage_id).is_err() {
        return false;
    }
    if models_dir.join(filename).exists() || models_dir.join(storage_id).join(filename).exists() {
        return true;
    }
    let default_dir = ModelStore::default_dir();
    if default_dir.join(filename).exists() || default_dir.join(storage_id).join(filename).exists() {
        return true;
    }
    if let Some(repo_models) = resolve_repo_relative_dir("models") {
        if repo_models.join(storage_id).join(filename).exists() {
            return true;
        }
    }
    false
}

/// Builds the full local hardware-aware model catalog from `catalog.json`.
pub fn get_model_catalog(specs: &SystemSpecs, enclave_dir: &Path) -> ModelCatalogResponse {
    let models_dir = get_models_directory(enclave_dir);
    let raw_models: Vec<CatalogModelSpec> =
        serde_json::from_str(CATALOG_JSON).expect("hardware/catalog.json must be valid JSON");

    let models = raw_models
        .into_iter()
        .map(|raw| {
            let model_id = raw.id.clone();
            let quants = raw
                .quants
                .into_iter()
                .map(|q| {
                    let is_compatible = q.always_compatible
                        || specs.gpu_vram_gb >= q.min_vram_gb
                        || q.min_ram_gb.is_some_and(|ram| specs.ram_total_gb >= ram);

                    let is_downloaded = if q.always_not_downloaded {
                        false
                    } else if q.storage_check_ids.is_empty() {
                        check_model_downloaded(&model_id, &q.filename, &models_dir)
                    } else {
                        q.storage_check_ids
                            .iter()
                            .any(|sid| check_model_downloaded(sid, &q.filename, &models_dir))
                    };

                    ModelQuant {
                        quant_id: q.quant_id,
                        filename: q.filename,
                        huggingface_repo: q.huggingface_repo,
                        huggingface_path: q.huggingface_path,
                        download_url: q.download_url,
                        precision: q.precision,
                        size_gb: q.size_gb,
                        min_vram_gb: q.min_vram_gb,
                        is_compatible,
                        is_downloaded,
                        download_progress: if is_downloaded { Some(1.0) } else { None },
                        recommended_for: q.recommended_for,
                    }
                })
                .collect();

            ModelDescriptor {
                id: model_id,
                name: raw.name,
                modality: raw.modality,
                author: raw.author,
                description: raw.description,
                is_preferred: raw.is_preferred,
                quants,
            }
        })
        .collect();

    let pool_summary =
        "The RTI control plane assigns model categories to online runners in your pool. Each runner maintains a local job queue, executes warm jobs first, and groups tasks to minimize model swaps. With enough combined compute across your runners, models remain hot in VRAM indefinitely with zero unloading required.".to_string();

    ModelCatalogResponse {
        specs: specs.clone(),
        models,
        peer_runners: Vec::new(),
        pool_summary,
    }
}

/// Computes an installation recommendation tailored to GPU VRAM and user strategy (`quality` or `parallelism`).
pub fn get_auto_mode_recommendation(
    specs: &SystemSpecs,
    strategy: &str,
    enclave_dir: &Path,
) -> AutoRecommendation {
    let models_dir = get_models_directory(enclave_dir);
    if strategy == "quality" {
        let (selected_quant, size) = if specs.gpu_vram_gb >= 64.0 {
            ("fl2va_bf16", 61.73)
        } else if specs.gpu_vram_gb >= 40.0 {
            ("fl2va_pruned_bf16", 37.46)
        } else if specs.gpu_vram_gb >= 32.0 {
            ("fl2va_int8_convrot", 31.70)
        } else {
            ("fl2va_pruned_int8_convrot", 19.53)
        };

        let mut selected = vec![
            SelectedModelPlan {
                model_id: "minimax-h3-pi-2step-dwd".to_string(),
                model_name: "Lakonik pi-H3 1.5 2-Step DWD (Preferred)".to_string(),
                modality: "Video".to_string(),
                quant_id: "pi_h3_2step_dwd_int8_convrot".to_string(),
                filename: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
                precision: "INT8 ConvRot pi-H3 1.5 2-Step DWD Adapter".to_string(),
                size_gb: 2.04,
                download_url: "https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
                is_downloaded: check_model_downloaded("minimax-h3", "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors", &models_dir),
            },
            SelectedModelPlan {
                model_id: "minimax-h3-pi-2step-dwd".to_string(),
                model_name: "MiniMax-H3 FL2VA Base DiT (Shared)".to_string(),
                modality: "Video".to_string(),
                quant_id: "fl2va_pruned_int8_convrot".to_string(),
                filename: "minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
                precision: "INT8 ConvRot Base".to_string(),
                size_gb: 19.53,
                download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
                is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &models_dir),
            },
        ];

        let total_vram = if selected_quant != "fl2va_pruned_int8_convrot" {
            let fname = format!("minimax_h3_{}.safetensors", selected_quant);
            selected.push(SelectedModelPlan {
                model_id: "minimax-h3".to_string(),
                model_name: "MiniMax-H3 Vanilla Studio".to_string(),
                modality: "Video".to_string(),
                quant_id: selected_quant.to_string(),
                filename: fname.clone(),
                precision: "Studio Quality INT8/BF16".to_string(),
                size_gb: size,
                download_url: format!("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/{}", fname),
                is_downloaded: check_model_downloaded("minimax-h3", &fname, &models_dir),
            });
            size
        } else {
            21.6
        };

        let (sn_quant, sn_file, sn_precision, sn_size) = if specs.gpu_vram_gb >= 48.0 {
            (
                "sensenova_u16_bf16",
                "SenseNova-U1.6-BF16.safetensors",
                "BF16 Full Precision Image Gen & Editing",
                35.07,
            )
        } else {
            (
                "sensenova_u16_int8_convrot",
                "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors",
                "INT8 ConvRot W8A8 Image Gen & Editing",
                18.87,
            )
        };

        selected.push(SelectedModelPlan {
            model_id: "sensenova-u1.6-8b-mot".to_string(),
            model_name: "SenseNova-U1.6 8B MoT (Image Gen & Editing)".to_string(),
            modality: "Image".to_string(),
            quant_id: sn_quant.to_string(),
            filename: sn_file.to_string(),
            precision: sn_precision.to_string(),
            size_gb: sn_size,
            download_url: format!(
                "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native/resolve/main/{}",
                sn_file
            ),
            is_downloaded: check_model_downloaded("sensenova-u1.6-8b-mot", sn_file, &models_dir),
        });
        selected.push(SelectedModelPlan {
            model_id: "sensenova-u1.6-8b-mot".to_string(),
            model_name: "SenseNova-U1.6 8-Step LoRA (High Detail)".to_string(),
            modality: "Image".to_string(),
            quant_id: "sensenova_u16_lora_8step".to_string(),
            filename: "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors".to_string(),
            precision: "BF16 8-Step Distilled LoRA".to_string(),
            size_gb: 1.76,
            download_url: "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs/resolve/main/SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors".to_string(),
            is_downloaded: check_model_downloaded(
                "sensenova-u1.6-8b-mot",
                "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors",
                &models_dir,
            ),
        });

        let peak_vram = total_vram.max(sn_size);
        AutoRecommendation {
            strategy: "quality".to_string(),
            title: "Prioritize Quality Mode (pi-H3 + SenseNova Image Edit + Studio Base)".to_string(),
            description: "Installs preferred Lakonik pi-H3 2-Step DWD, highest-precision vanilla MiniMax-H3, and SenseNova-U1.6 image generation & editing with the 8-step detail LoRA calibrated for your GPU.".to_string(),
            selected_models: selected,
            total_vram_required_gb: (peak_vram * 10.0).round() / 10.0,
            fits_in_vram: specs.gpu_vram_gb >= peak_vram,
        }
    } else {
        let (sn_quant, sn_file, sn_precision, sn_size) = if specs.gpu_vram_gb >= 48.0 {
            (
                "sensenova_u16_bf16",
                "SenseNova-U1.6-BF16.safetensors",
                "BF16 Full Precision Image Gen & Editing",
                35.07,
            )
        } else {
            (
                "sensenova_u16_int8_convrot",
                "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors",
                "INT8 ConvRot W8A8 Image Gen & Editing",
                18.87,
            )
        };
        let peak_vram = if specs.gpu_vram_gb >= 48.0 { 35.1 } else { 21.6 };
        let selected = vec![
            SelectedModelPlan {
                model_id: "minimax-h3-pi-2step-dwd".to_string(),
                model_name: "Lakonik pi-H3 1.5 2-Step DWD (Recommended)".to_string(),
                modality: "Video".to_string(),
                quant_id: "pi_h3_2step_dwd_int8_convrot".to_string(),
                filename: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
                precision: "INT8 ConvRot pi-H3 1.5 2-Step DWD".to_string(),
                size_gb: 2.04,
                download_url: "https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
                is_downloaded: check_model_downloaded("minimax-h3", "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors", &models_dir),
            },
            SelectedModelPlan {
                model_id: "minimax-h3-pi-2step-dwd".to_string(),
                model_name: "MiniMax-H3 FL2VA Base DiT (Shared)".to_string(),
                modality: "Video".to_string(),
                quant_id: "fl2va_pruned_int8_convrot".to_string(),
                filename: "minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
                precision: "INT8 ConvRot Base".to_string(),
                size_gb: 19.53,
                download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
                is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &models_dir),
            },
            SelectedModelPlan {
                model_id: "sensenova-u1.6-8b-mot".to_string(),
                model_name: "SenseNova-U1.6 8B MoT (Image Gen & Editing)".to_string(),
                modality: "Image".to_string(),
                quant_id: sn_quant.to_string(),
                filename: sn_file.to_string(),
                precision: sn_precision.to_string(),
                size_gb: sn_size,
                download_url: format!(
                    "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native/resolve/main/{}",
                    sn_file
                ),
                is_downloaded: check_model_downloaded("sensenova-u1.6-8b-mot", sn_file, &models_dir),
            },
            SelectedModelPlan {
                model_id: "sensenova-u1.6-8b-mot".to_string(),
                model_name: "SenseNova-U1.6 4-Step LoRA (Fast Turbo)".to_string(),
                modality: "Image".to_string(),
                quant_id: "sensenova_u16_lora_4step".to_string(),
                filename: "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors".to_string(),
                precision: "BF16 4-Step Distilled LoRA".to_string(),
                size_gb: 1.76,
                download_url: "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs/resolve/main/SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors".to_string(),
                is_downloaded: check_model_downloaded(
                    "sensenova-u1.6-8b-mot",
                    "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors",
                    &models_dir,
                ),
            },
            SelectedModelPlan {
                model_id: "ace-music-v1-flash".to_string(),
                model_name: "ACE Music V1 Flash (Recommended)".to_string(),
                modality: "Audio & Music".to_string(),
                quant_id: "acemusic_v1_flash_bf16".to_string(),
                filename: "dit/weights.safetensors".to_string(),
                precision: "BF16 48 kHz Stereo Music".to_string(),
                size_gb: 5.88,
                download_url: "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/main/dit/weights.safetensors".to_string(),
                is_downloaded: check_model_downloaded("ace-music-v1-flash", "dit/weights.safetensors", &models_dir),
            },
            SelectedModelPlan {
                model_id: "ming-3.0-tts-0.5b".to_string(),
                model_name: "Ming 3.0 TTS 0.5B (Recommended)".to_string(),
                modality: "Text-to-Speech".to_string(),
                quant_id: "ming_3_0_tts_0_5b_bf16".to_string(),
                filename: "model.safetensors".to_string(),
                precision: "BF16 Voice Cloning & TTS".to_string(),
                size_gb: 2.96,
                download_url: "https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B/resolve/main/model.safetensors".to_string(),
                is_downloaded: check_model_downloaded("ming-3.0-tts-0.5b", "model.safetensors", &models_dir),
            },
        ];

        AutoRecommendation {
            strategy: "parallelism".to_string(),
            title: "RTI Recommended Standard (pi-H3 + SenseNova Image Edit + ACE Music Flash + Ming TTS)".to_string(),
            description: "Installs the complete 4-model RTI studio stack calibrated for your GPU: Lakonik pi-H3 for synced video+audio, SenseNova-U1.6 for 4K image generation & editing, ACE Music V1 Flash for 48 kHz stereo scores, and Ming 3.0 TTS for zero-shot voice cloning.".to_string(),
            selected_models: selected,
            total_vram_required_gb: peak_vram,
            fits_in_vram: specs.gpu_vram_gb >= peak_vram,
        }
    }
}

fn find_model<'a>(catalog: &'a ModelCatalogResponse, id: &str, missing: &str) -> Result<&'a ModelDescriptor, String> {
    catalog
        .models
        .iter()
        .find(|m| m.id == id)
        .ok_or_else(|| missing.to_string())
}

fn find_quant(model: &ModelDescriptor, quant_id: &str) -> Option<ModelQuant> {
    model.quants.iter().find(|q| q.quant_id == quant_id).cloned()
}

fn companion_quants(model: &ModelDescriptor) -> Vec<ModelQuant> {
    model
        .quants
        .iter()
        .filter(|q| q.recommended_for.as_deref() == Some("companion"))
        .cloned()
        .collect()
}

/// Resolves exact primary + companion `.safetensors` weights for a given model family and detected VRAM.
pub fn get_auto_download_plan(
    family: &str,
    specs: &SystemSpecs,
    enclave_dir: &Path,
) -> Result<AutoDownloadPlan, String> {
    let catalog = get_model_catalog(specs, enclave_dir);
    let lower_family = family.to_ascii_lowercase();

    if lower_family.contains("wan") {
        let wan = find_model(&catalog, "wan-2.1", "Wan 2.1 model definition not found")?;
        let proto = find_quant(wan, "wan2.1_t2v_1.3B_fp16")
            .ok_or_else(|| "Wan 1.3B quant not found".to_string())?;
        let quality = if specs.gpu_vram_gb >= 30.0 {
            find_quant(wan, "wan2.1_t2v_14B_fp16")
                .or_else(|| find_quant(wan, "wan2.1_t2v_14B_fp8_e4m3fn"))
                .unwrap_or_else(|| proto.clone())
        } else if specs.gpu_vram_gb >= 20.0 {
            find_quant(wan, "wan2.1_t2v_14B_fp8_e4m3fn").unwrap_or_else(|| proto.clone())
        } else {
            proto.clone()
        };
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired Wan 2.1 1.3B ({:.1} GB) for rapid drafting and Wan 2.1 14B ({:.1} GB) for studio production quality.",
            specs.gpu_name, specs.gpu_vram_gb, proto.size_gb, quality.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "wan-2.1".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: companion_quants(wan),
            explanation,
        });
    }

    if lower_family.contains("ref2va-turbo-8step")
        || lower_family.contains("ref2v-turbo-8step")
        || lower_family.contains("ref2va_turbo_8step")
    {
        let r8 = find_model(
            &catalog,
            "minimax-h3-ref2va-turbo-8step",
            "LightX2V Ref2VA Turbo 8-Step model definition not found",
        )?;
        let adapter = find_quant(r8, "lightx2v_ref2v_turbo_8step_bf16")
            .ok_or_else(|| "LightX2V Ref2VA Turbo 8-step LoRA quant not found".to_string())?;
        let companions = r8.quants.iter().filter(|q| q.quant_id != adapter.quant_id).cloned().collect();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected LightX2V Ref2VA Turbo 8-Step v1.1 768p LoRA ({:.2} GB) + shared MiniMax-H3 Ref2VA INT8 base & Qwen3-VL/Video/Audio VAE companions for higher-fidelity <Audio 1> voice cloning and multi-image consistency.",
            specs.gpu_name, specs.gpu_vram_gb, adapter.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "minimax-h3-ref2va-turbo-8step".to_string(),
            fast_prototyping_quant: adapter.clone(),
            studio_quality_quant: adapter,
            companion_files: companions,
            explanation,
        });
    }

    if lower_family.contains("ref2va-turbo")
        || lower_family.contains("ref2v-turbo")
        || lower_family.contains("ref2va_turbo")
        || lower_family.contains("lightx2v")
    {
        let r4 = find_model(
            &catalog,
            "minimax-h3-ref2va-turbo-4step",
            "LightX2V Ref2VA Turbo 4-Step model definition not found",
        )?;
        let adapter = find_quant(r4, "lightx2v_ref2v_turbo_4step_bf16")
            .ok_or_else(|| "LightX2V Ref2VA Turbo 4-step LoRA quant not found".to_string())?;
        let companions = r4.quants.iter().filter(|q| q.quant_id != adapter.quant_id).cloned().collect();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected LightX2V Ref2VA Turbo 4-Step v1.0 768p LoRA ({:.2} GB) + shared MiniMax-H3 Ref2VA INT8 base & Qwen3-VL/Video/Audio VAE companions for fast 4-step <Audio 1> voice cloning and multi-image consistency.",
            specs.gpu_name, specs.gpu_vram_gb, adapter.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "minimax-h3-ref2va-turbo-4step".to_string(),
            fast_prototyping_quant: adapter.clone(),
            studio_quality_quant: adapter,
            companion_files: companions,
            explanation,
        });
    }

    if lower_family.contains("pi-4step-dwd") || lower_family.contains("4step-dwd") || lower_family.contains("4step_dwd") {
        let pih3_4 = find_model(&catalog, "minimax-h3-pi-4step-dwd", "Lakonik pi-H3 4-Step DWD model definition not found")?;
        let adapter = find_quant(pih3_4, "pi_h3_4step_dwd_int8_convrot")
            .ok_or_else(|| "pi-H3 4-step DWD adapter quant not found".to_string())?;
        let companions = pih3_4.quants.iter().filter(|q| q.quant_id != adapter.quant_id).cloned().collect();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected High-Fidelity Lakonik pi-H3 1.5 4-Step DWD adapter ({:.2} GB) + shared MiniMax-H3 FL2VA INT8 base & Qwen3-VL/VAE companions for sharper textures, improved I2V consistency, and reduced flicker without Video VAE decoding.",
            specs.gpu_name, specs.gpu_vram_gb, adapter.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "minimax-h3-pi-4step-dwd".to_string(),
            fast_prototyping_quant: adapter.clone(),
            studio_quality_quant: adapter,
            companion_files: companions,
            explanation,
        });
    }

    if lower_family.contains("pi-h3") || lower_family.contains("pi_h3") || lower_family.contains("dwd") {
        let pih3 = find_model(&catalog, "minimax-h3-pi-2step-dwd", "Lakonik pi-H3 2-Step DWD model definition not found")?;
        let adapter = find_quant(pih3, "pi_h3_2step_dwd_int8_convrot")
            .ok_or_else(|| "pi-H3 2-step DWD adapter quant not found".to_string())?;
        let companions = pih3.quants.iter().filter(|q| q.quant_id != adapter.quant_id).cloned().collect();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected Preferred Lakonik pi-H3 1.5 2-Step DWD adapter ({:.2} GB) + shared MiniMax-H3 FL2VA INT8 base & Qwen3-VL/VAE companions for 10x faster 2-step video+audio generation with improved I2V consistency.",
            specs.gpu_name, specs.gpu_vram_gb, adapter.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "minimax-h3-pi-2step-dwd".to_string(),
            fast_prototyping_quant: adapter.clone(),
            studio_quality_quant: adapter,
            companion_files: companions,
            explanation,
        });
    }

    if lower_family.contains("fastvideo") || lower_family.contains("fasth3") {
        let fv = find_model(&catalog, "minimax-h3-fastvideo", "FastVideo FastH3 model definition not found")?;
        let proto = find_quant(fv, "fasth3_8step_pruned_int8_convrot")
            .or_else(|| fv.quants.iter().find(|q| q.quant_id.contains("int8")).cloned())
            .ok_or_else(|| "FastVideo quant not found".to_string())?;
        let quality = if specs.gpu_vram_gb >= 40.0 {
            fv.quants.iter().find(|q| q.quant_id.contains("bf16")).cloned().unwrap_or_else(|| proto.clone())
        } else {
            proto.clone()
        };
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired FastVideo FastH3 8-Step Distilled ({:.1} GB) with Video Sparse Attention and shared Qwen3-VL/VAE companions for 5x faster generation and synchronized audio.",
            specs.gpu_name, specs.gpu_vram_gb, proto.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "minimax-h3-fastvideo".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: companion_quants(fv),
            explanation,
        });
    }

    if lower_family.contains("minimax") {
        let mm = find_model(&catalog, "minimax-h3", "MiniMax H3 model definition not found")?;
        let proto = find_quant(mm, "fl2va_pruned_int8_convrot")
            .or_else(|| find_quant(mm, "fl2va_pruned_w6a8"))
            .ok_or_else(|| "MiniMax fast draft quant not found".to_string())?;
        let quality = if specs.gpu_vram_gb >= 30.0 {
            find_quant(mm, "fl2va_int8_convrot").unwrap_or_else(|| proto.clone())
        } else {
            proto.clone()
        };
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired Vanilla MiniMax-H3 Pruned INT8 ({:.1} GB) for fast scene blocking and Unpruned INT8 ConvRot ({:.1} GB) for studio cinema takes (+ VAE & Qwen3-VL companions).",
            specs.gpu_name, specs.gpu_vram_gb, proto.size_gb, quality.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "minimax-h3".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: companion_quants(mm),
            explanation,
        });
    }

    if lower_family.contains("sensenova") || lower_family == "image" {
        let sn = find_model(&catalog, "sensenova-u1.6-8b-mot", "SenseNova-U1.6 model definition not found")?;
        let proto = find_quant(sn, "sensenova_u16_int8_convrot").unwrap_or_else(|| sn.quants[0].clone());
        let quality = if specs.gpu_vram_gb >= 48.0 {
            find_quant(sn, "sensenova_u16_bf16").unwrap_or_else(|| proto.clone())
        } else {
            proto.clone()
        };
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected SenseNova-U1.6-8B-MoT ({:.2} GB) + 4-step & 8-step distilled .safetensors LoRAs for pure-Rust Candle text-to-image (up to 4K) and multi-reference image editing.",
            specs.gpu_name, specs.gpu_vram_gb, quality.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "sensenova-u1.6-8b-mot".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: companion_quants(sn),
            explanation,
        });
    }

    if lower_family.contains("ace-music") || lower_family.contains("acemusic") || lower_family == "music" {
        let flash = find_model(&catalog, "ace-music-v1-flash", "ACE Music V1 Flash model definition not found")?;
        let quant = flash.quants[0].clone();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected ACE Music V1 Flash FlowText2Music DiT ({:.2} GB) + Looped Qwen3.5-2B LM (3.90 GB) + EAR_VAE2 48 kHz SpecDecoder (0.72 GB) — 100% pure-Rust .safetensors music synthesis.",
            specs.gpu_name, specs.gpu_vram_gb, quant.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "ace-music-v1-flash".to_string(),
            fast_prototyping_quant: quant.clone(),
            studio_quality_quant: quant,
            companion_files: companion_quants(flash),
            explanation,
        });
    }

    if lower_family.contains("ace-step") || lower_family.contains("acestep") {
        let ace = find_model(&catalog, "ace-step-1.5", "ACE-Step 1.5 model definition not found")?;
        let quant = ace.quants[0].clone();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected ACE-Step 1.5 Turbo DiT ({:.2} GB) + Qwen3-Embedding-0.6B (1.19 GB) + AutoencoderOobleck 48 kHz Stereo VAE (0.34 GB) — 100% pure-Rust .safetensors music synthesis.",
            specs.gpu_name, specs.gpu_vram_gb, quant.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "ace-step-1.5".to_string(),
            fast_prototyping_quant: quant.clone(),
            studio_quality_quant: quant,
            companion_files: companion_quants(ace),
            explanation,
        });
    }

    if lower_family.contains("ming") || lower_family.contains("tts") {
        let ming = find_model(&catalog, "ming-3.0-tts-0.5b", "Ming 3.0 TTS model definition not found")?;
        let quant = ming.quants[0].clone();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected Ming 3.0 TTS 0.5B ({:.2} GB) + converted CAM++ speaker extractor (campplus.safetensors from spaces/neilrao42/rti-models) for zero-shot 44.1 kHz speech synthesis and reference voice cloning.",
            specs.gpu_name, specs.gpu_vram_gb, quant.size_gb
        );
        return Ok(AutoDownloadPlan {
            family: "ming-3.0-tts-0.5b".to_string(),
            fast_prototyping_quant: quant.clone(),
            studio_quality_quant: quant,
            companion_files: companion_quants(ming),
            explanation,
        });
    }

    if lower_family.contains("ltx") {
        let ltx = find_model(&catalog, "ltx-video", "LTX-Video model definition not found")?;
        let proto = find_quant(ltx, "ltx_video_2b_fast").unwrap_or_else(|| ltx.quants[0].clone());
        let quality = find_quant(ltx, "ltx_video_2b_cinema").unwrap_or_else(|| proto.clone());
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired LTX-Video 2B for rapid Euler drafts and 30-step spatial-temporal guidance (STG-A) for crisp cinema rendering.",
            specs.gpu_name, specs.gpu_vram_gb
        );
        return Ok(AutoDownloadPlan {
            family: "ltx-video".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: Vec::new(),
            explanation,
        });
    }

    Err(format!(
        "Unknown model family: {}. Supported: minimax-h3-pi-2step-dwd (pi-h3), minimax-h3, minimax-h3-fastvideo, ace-music-v1-flash, ace-step-1.5, wan-2.1, ming-3.0-tts-0.5b, ltx-video",
        family
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::detect_hardware;

    fn mock_specs(vram_gb: f64) -> SystemSpecs {
        SystemSpecs {
            gpu_name: "Test GPU".to_string(),
            gpu_vram_gb: vram_gb,
            gpu_vram_formatted: format!("{:.0} GB", vram_gb),
            cpu_name: "Test CPU".to_string(),
            cpu_cores: 16,
            ram_total_gb: 64.0,
            ram_formatted: "64 GB".to_string(),
            disk_total_gb: 1000.0,
            disk_free_gb: 500.0,
            disk_formatted: "500 GB free".to_string(),
        }
    }

    #[test]
    fn test_native_hardware_detection() {
        let temp_dir = std::env::temp_dir();
        let specs = detect_hardware(&temp_dir);
        assert!(!specs.cpu_name.is_empty());
        assert!(specs.cpu_cores > 0);
        #[cfg(target_os = "windows")]
        {
            assert!(specs.ram_total_gb > 0.0);
            assert!(specs.disk_total_gb > 0.0);
            assert!(!specs.gpu_name.is_empty());
        }
    }

    #[test]
    fn test_catalog_lists_pi_h3_first_and_preferred_alongside_vanilla_and_fasth3() {
        let temp_dir = std::env::temp_dir().join("rti_test_catalog_pi_h3");
        let specs = mock_specs(32.0);
        let catalog = get_model_catalog(&specs, &temp_dir);

        assert!(!catalog.models.is_empty());
        assert!(catalog.peer_runners.is_empty());
        let first = &catalog.models[0];
        assert_eq!(first.id, "minimax-h3-pi-2step-dwd");
        assert!(first.is_preferred);
        assert!(first.quants.iter().any(|q| q.filename == "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors"));
        assert!(first.quants.iter().any(|q| q.filename == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"));

        let vanilla = catalog.models.iter().find(|m| m.id == "minimax-h3").expect("vanilla minimax-h3 present");
        assert!(!vanilla.is_preferred);
        let fasth3 = catalog.models.iter().find(|m| m.id == "minimax-h3-fastvideo").expect("fastvideo fasth3 present");
        assert!(!fasth3.is_preferred);

        for m in &catalog.models {
            for q in &m.quants {
                assert!(q.filename.ends_with(".safetensors"), "Non-safetensors weight found: {}", q.filename);
                assert!(q.download_url.ends_with(".safetensors"), "Non-safetensors URL found: {}", q.download_url);
            }
        }
    }

    #[test]
    fn test_auto_download_plans_distinguish_pi_h3_vanilla_and_fasth3() {
        let temp_dir = std::env::temp_dir().join("rti_test_plans_pi_h3");
        let specs = mock_specs(32.0);

        let pi_plan = get_auto_download_plan("minimax-h3-pi-2step-dwd", &specs, &temp_dir).unwrap();
        assert_eq!(pi_plan.family, "minimax-h3-pi-2step-dwd");
        assert_eq!(pi_plan.fast_prototyping_quant.quant_id, "pi_h3_2step_dwd_int8_convrot");
        assert!(pi_plan.companion_files.iter().any(|q| q.quant_id == "fl2va_pruned_int8_convrot"));
        assert!(pi_plan.companion_files.iter().any(|q| q.quant_id == "qwen3vl_32b_minimax_h3_int8_convrot"));
        assert!(pi_plan.companion_files.iter().any(|q| q.quant_id == "minimax_h3_audio_vae_fp32"));

        let pi_alias_plan = get_auto_download_plan("pi-h3", &specs, &temp_dir).unwrap();
        assert_eq!(pi_alias_plan.family, "minimax-h3-pi-2step-dwd");

        let fast_plan = get_auto_download_plan("minimax-h3-fastvideo", &specs, &temp_dir).unwrap();
        assert_eq!(fast_plan.family, "minimax-h3-fastvideo");
        assert_eq!(fast_plan.fast_prototyping_quant.quant_id, "fasth3_8step_pruned_int8_convrot");
        assert!(fast_plan.companion_files.iter().any(|q| q.quant_id == "qwen3vl_32b_minimax_h3_int8_convrot"));

        let vanilla_plan = get_auto_download_plan("minimax-h3", &specs, &temp_dir).unwrap();
        assert_eq!(vanilla_plan.family, "minimax-h3");
        assert_eq!(vanilla_plan.fast_prototyping_quant.quant_id, "fl2va_pruned_int8_convrot");

        let r4_plan = get_auto_download_plan("minimax-h3-ref2va-turbo-4step", &specs, &temp_dir).unwrap();
        assert_eq!(r4_plan.family, "minimax-h3-ref2va-turbo-4step");
        assert_eq!(r4_plan.fast_prototyping_quant.quant_id, "lightx2v_ref2v_turbo_4step_bf16");
        assert!(r4_plan.companion_files.iter().any(|q| q.quant_id == "ref2va_pruned_int8_convrot"));
        assert!(r4_plan.companion_files.iter().any(|q| q.quant_id == "minimax_h3_video_vae_int8_convrot"));
        assert!(r4_plan.companion_files.iter().any(|q| q.quant_id == "minimax_h3_audio_vae_fp32"));

        let r8_plan = get_auto_download_plan("minimax-h3-ref2va-turbo-8step", &specs, &temp_dir).unwrap();
        assert_eq!(r8_plan.family, "minimax-h3-ref2va-turbo-8step");
        assert_eq!(r8_plan.studio_quality_quant.quant_id, "lightx2v_ref2v_turbo_8step_bf16");
    }

    #[test]
    fn test_auto_mode_recommendation_prefers_pi_h3() {
        let temp_dir = std::env::temp_dir().join("rti_test_automode_pi_h3");
        let specs = mock_specs(32.0);
        let par = get_auto_mode_recommendation(&specs, "parallelism", &temp_dir);
        assert_eq!(par.selected_models[0].model_id, "minimax-h3-pi-2step-dwd");
        assert_eq!(par.selected_models[0].quant_id, "pi_h3_2step_dwd_int8_convrot");
        assert!(par.selected_models.iter().any(|m| m.model_id == "sensenova-u1.6-8b-mot" && m.quant_id == "sensenova_u16_int8_convrot"));

        let qual = get_auto_mode_recommendation(&specs, "quality", &temp_dir);
        assert_eq!(qual.selected_models[0].model_id, "minimax-h3-pi-2step-dwd");
        assert!(qual.selected_models.iter().any(|m| m.model_id == "sensenova-u1.6-8b-mot" && m.quant_id == "sensenova_u16_int8_convrot"));

        let specs_64 = mock_specs(64.0);
        let par_64 = get_auto_mode_recommendation(&specs_64, "parallelism", &temp_dir);
        assert!(par_64.selected_models.iter().any(|m| m.model_id == "sensenova-u1.6-8b-mot" && m.quant_id == "sensenova_u16_bf16"));
    }

    #[test]
    fn test_acestep_1_5_catalog_and_download_plan_strictly_safetensors() {
        let temp_dir = std::env::temp_dir().join("rti_test_acestep_catalog");
        let specs = mock_specs(24.0);
        let plan = get_auto_download_plan("ace-step-1.5", &specs, &temp_dir).unwrap();
        assert_eq!(plan.family, "ace-step-1.5");
        assert_eq!(plan.fast_prototyping_quant.filename, "acestep_v15_turbo.safetensors");
        assert_eq!(plan.companion_files.len(), 2);
        assert!(plan.companion_files.iter().any(|q| q.filename == "acestep_qwen3_embedding_0.6b.safetensors"));
        assert!(plan.companion_files.iter().any(|q| q.filename == "acestep_oobleck_vae.safetensors"));
        for q in std::iter::once(&plan.fast_prototyping_quant).chain(plan.companion_files.iter()) {
            assert!(q.filename.ends_with(".safetensors"));
            assert!(q.download_url.ends_with(".safetensors"));
        }
    }

    #[test]
    fn test_sensenova_u16_catalog_and_download_plan_strictly_safetensors() {
        let temp_dir = std::env::temp_dir().join("rti_test_sensenova_catalog");
        let specs_24 = mock_specs(24.0);
        let plan_24 = get_auto_download_plan("sensenova-u1.6-8b-mot", &specs_24, &temp_dir).unwrap();
        assert_eq!(plan_24.family, "sensenova-u1.6-8b-mot");
        assert_eq!(plan_24.fast_prototyping_quant.filename, "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors");
        assert_eq!(plan_24.studio_quality_quant.filename, "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors");
        assert!(plan_24.companion_files.iter().any(|q| q.filename == "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors"));
        assert!(plan_24.companion_files.iter().any(|q| q.filename == "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors"));

        let specs_128 = mock_specs(128.0);
        let plan_128 = get_auto_download_plan("sensenova", &specs_128, &temp_dir).unwrap();
        assert_eq!(plan_128.studio_quality_quant.filename, "SenseNova-U1.6-BF16.safetensors");
        for q in std::iter::once(&plan_128.fast_prototyping_quant)
            .chain(std::iter::once(&plan_128.studio_quality_quant))
            .chain(plan_128.companion_files.iter())
        {
            assert!(q.filename.ends_with(".safetensors"));
            assert!(q.download_url.ends_with(".safetensors"));
        }
    }
}
