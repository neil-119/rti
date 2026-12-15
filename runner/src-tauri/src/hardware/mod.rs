//! Hardware detection and declarative `.safetensors`-only model catalog.

pub mod catalog;
pub mod probe;

pub use catalog::{
    canonical_storage_model_id, get_auto_download_plan, get_auto_mode_recommendation,
    get_model_catalog, get_models_directory, AutoDownloadPlan, AutoRecommendation,
    ModelCatalogResponse, ModelDescriptor, ModelQuant, PeerRunnerRole, SelectedModelPlan,
};
pub use probe::{detect_hardware, SystemSpecs};
