use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub type EvictCallback = Arc<dyn Fn() + Send + Sync>;

/// Coordinates resident VRAM/unified-memory caches across all heavy Rust inference pipelines
/// so switching models automatically evicts competing caches and post-job unload honors
/// `auto_unload_models`.
pub struct ResidentModelManager {
    auto_unload: AtomicBool,
    evictors: Mutex<BTreeMap<String, EvictCallback>>,
}

static GLOBAL_VRAM_MANAGER: OnceLock<ResidentModelManager> = OnceLock::new();

impl ResidentModelManager {
    pub fn new() -> Self {
        let mgr = Self {
            auto_unload: AtomicBool::new(false),
            evictors: Mutex::new(BTreeMap::new()),
        };
        mgr.register_default_pipelines();
        mgr
    }

    pub fn global() -> &'static Self {
        GLOBAL_VRAM_MANAGER.get_or_init(Self::new)
    }

    fn register_default_pipelines(&self) {
        self.register_evictor(
            "minimax",
            Arc::new(super::minimax_pipeline::clear_resident_minimax_cache),
        );
        self.register_evictor(
            "acestep",
            Arc::new(super::acestep_pipeline::clear_resident_acestep_cache),
        );
        self.register_evictor(
            "acemusic_flash",
            Arc::new(super::acemusic_pipeline::clear_resident_acemusic_flash_cache),
        );
        self.register_evictor(
            "seedvr2",
            Arc::new(super::seedvr2_pipeline::clear_resident_seedvr2_cache),
        );
        self.register_evictor(
            "span",
            Arc::new(super::span_upscaler::clear_resident_span_cache),
        );
        self.register_evictor(
            "sensenova",
            Arc::new(super::sensenova_pipeline::clear_resident_sensenova_cache),
        );
        self.register_evictor(
            "ming_tts",
            Arc::new(super::ming_tts::clear_resident_ming_cache),
        );
    }

    pub fn register_evictor(&self, key: impl Into<String>, evictor: EvictCallback) {
        if let Ok(mut map) = self.evictors.lock() {
            map.insert(key.into(), evictor);
        }
    }

    pub fn set_auto_unload(&self, enabled: bool) {
        self.auto_unload.store(enabled, Ordering::Relaxed);
        if enabled {
            self.unload_all();
        }
    }

    pub fn is_auto_unload_enabled(&self) -> bool {
        self.auto_unload.load(Ordering::Relaxed)
    }

    /// Evicts every pipeline except `active_key` before loading heavy weights onto CUDA/Metal.
    pub fn prepare_for(&self, active_key: &str) {
        let callbacks: Vec<(String, EvictCallback)> = self
            .evictors
            .lock()
            .map(|map| {
                map.iter()
                    .filter(|(k, _)| k.as_str() != active_key)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default();

        for (_k, cb) in callbacks {
            cb();
        }
    }

    /// Evicts all resident model caches across every registered pipeline.
    pub fn unload_all(&self) {
        let callbacks: Vec<EvictCallback> = self
            .evictors
            .lock()
            .map(|map| map.values().cloned().collect())
            .unwrap_or_default();
        for cb in callbacks {
            cb();
        }
    }

    /// Unloads all caches if `auto_unload_models` is currently active.
    pub fn unload_if_auto_enabled(&self, override_enabled: Option<bool>) {
        if override_enabled.unwrap_or_else(|| self.is_auto_unload_enabled()) {
            self.unload_all();
        }
    }
}

pub fn vram_manager() -> &'static ResidentModelManager {
    ResidentModelManager::global()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn test_resident_model_manager_prepare_and_unload() {
        let mgr = ResidentModelManager {
            auto_unload: AtomicBool::new(false),
            evictors: Mutex::new(BTreeMap::new()),
        };
        let a_hits = Arc::new(AtomicUsize::new(0));
        let b_hits = Arc::new(AtomicUsize::new(0));

        let a_ref = a_hits.clone();
        let b_ref = b_hits.clone();
        mgr.register_evictor("pipe_a", Arc::new(move || { a_ref.fetch_add(1, Ordering::Relaxed); }));
        mgr.register_evictor("pipe_b", Arc::new(move || { b_ref.fetch_add(1, Ordering::Relaxed); }));

        mgr.prepare_for("pipe_a");
        assert_eq!(a_hits.load(Ordering::Relaxed), 0);
        assert_eq!(b_hits.load(Ordering::Relaxed), 1);

        mgr.unload_if_auto_enabled(Some(false));
        assert_eq!(a_hits.load(Ordering::Relaxed), 0);

        mgr.set_auto_unload(true);
        assert!(mgr.is_auto_unload_enabled());
        assert_eq!(a_hits.load(Ordering::Relaxed), 1);
        assert_eq!(b_hits.load(Ordering::Relaxed), 2);
    }
}
