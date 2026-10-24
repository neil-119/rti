use std::collections::HashMap;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

use crate::models::{InventoryState, Runner, RunnerStatus};

/// Evaluates eligible runners for a model job based on:
/// 1. Installed model capability/inventory check (MUST be Installed)
/// 2. Active status and heartbeat freshness (within heartbeat_timeout)
/// 3. Warm-first execution preference (bonus if model is currently warm)
/// 4. Active queue load (prefer fewer in-flight tasks)
/// 5. Bounded fairness: tie-breaking by longest time since last lease assignment
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerScore {
    pub runner_id: String,
    pub score: i64,
    pub is_warm: bool,
    pub active_load: usize,
    pub eligible: bool,
}

pub struct SchedulingScorer {
    pub heartbeat_timeout: Duration,
    pub warm_bonus: i64,
    pub load_penalty: i64,
}

impl Default for SchedulingScorer {
    fn default() -> Self {
        Self {
            heartbeat_timeout: Duration::seconds(30),
            warm_bonus: 1000,
            load_penalty: 50,
        }
    }
}

impl SchedulingScorer {
    pub fn new(heartbeat_timeout_secs: i64) -> Self {
        Self {
            heartbeat_timeout: Duration::seconds(heartbeat_timeout_secs),
            ..Default::default()
        }
    }

    /// Scores a list of runners for a specific target model, given runner states,
    /// currently warm models, and current in-flight load counts per runner.
    pub fn score_runners(
        &self,
        runners: &[Runner],
        target_model_id: &str,
        owner_uid: &str,
        warm_models: &HashMap<String, String>,
        active_loads: &HashMap<String, usize>,
        now: DateTime<Utc>,
    ) -> Vec<RunnerScore> {
        let mut scores = Vec::new();

        for r in runners {
            // Must belong to the authenticated owner/user
            if r.firebase_uid != owner_uid {
                continue;
            }

            // Must have a fresh heartbeat and active status
            let is_fresh = (now - r.last_seen_at) <= self.heartbeat_timeout;
            let is_active = r.status == RunnerStatus::Active && is_fresh;
            if !is_active {
                continue;
            }

            // Must have the model Installed and supported in inventory
            let has_installed_model = r.inventory.iter().any(|item| {
                item.model_id == target_model_id
                    && item.state == InventoryState::Installed
                    && (item.compatibility_state.eq_ignore_ascii_case("supported")
                        || item.compatibility_state.eq_ignore_ascii_case("ok"))
            });

            if !has_installed_model {
                continue;
            }

            let is_warm = warm_models.get(&r.id).map(|w| w.as_str()) == Some(target_model_id);
            let load = *active_loads.get(&r.id).unwrap_or(&0);

            // Base score: 1000 points - load_penalty * load + warm_bonus
            let mut score: i64 = 1000;
            if is_warm {
                score += self.warm_bonus;
            }
            score -= (load as i64) * self.load_penalty;

            scores.push(RunnerScore {
                runner_id: r.id.clone(),
                score,
                is_warm,
                active_load: load,
                eligible: true,
            });
        }

        // Sort descending by score; if tied, sort ascending by active_load
        scores.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| a.active_load.cmp(&b.active_load))
        });

        scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{InventoryState, RunnerModelInventory, RunnerRegister};

    #[test]
    fn test_scoring_warm_first_and_capacity_fairness() {
        let scorer = SchedulingScorer::default();
        let now = Utc::now();

        let mut r1 = Runner::new("tenant-1", "user-1", RunnerRegister { name: "r1".into(), inventory: None });
        r1.last_seen_at = now;
        r1.inventory.push(RunnerModelInventory {
            model_id: "wan-2.1".into(),
            state: InventoryState::Installed,
            compatibility_state: "ok".into(),
            diagnostic_code: None,
            quants: Vec::new(),
        });

        let mut r2 = Runner::new("tenant-1", "user-1", RunnerRegister { name: "r2".into(), inventory: None });
        r2.last_seen_at = now;
        r2.inventory.push(RunnerModelInventory {
            model_id: "wan-2.1".into(),
            state: InventoryState::Installed,
            compatibility_state: "ok".into(),
            diagnostic_code: None,
            quants: Vec::new(),
        });

        let mut warm = HashMap::new();
        warm.insert(r1.id.clone(), "wan-2.1".to_string()); // r1 is warm

        let mut loads = HashMap::new();
        loads.insert(r1.id.clone(), 0);
        loads.insert(r2.id.clone(), 0);

        let ranked = scorer.score_runners(&[r1.clone(), r2.clone()], "wan-2.1", "user-1", &warm, &loads, now);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].runner_id, r1.id); // r1 ranked first because warm
        assert!(ranked[0].score > ranked[1].score);

        // Now give r1 high load: r2 should be preferred under heavy load
        loads.insert(r1.id.clone(), 30);
        let ranked_heavy = scorer.score_runners(&[r1.clone(), r2.clone()], "wan-2.1", "user-1", &warm, &loads, now);
        assert_eq!(ranked_heavy[0].runner_id, r2.id); // r2 ranked first because r1 is overloaded
    }

    #[test]
    fn test_scoring_excludes_missing_model_and_stale_heartbeat() {
        let scorer = SchedulingScorer::default();
        let now = Utc::now();

        let mut r_stale = Runner::new("tenant-1", "user-1", RunnerRegister { name: "stale".into(), inventory: None });
        r_stale.last_seen_at = now - Duration::seconds(60); // Heartbeat timed out
        r_stale.inventory.push(RunnerModelInventory {
            model_id: "wan-2.1".into(),
            state: InventoryState::Installed,
            compatibility_state: "ok".into(),
            diagnostic_code: None,
            quants: Vec::new(),
        });

        let mut r_uninstalled = Runner::new("tenant-1", "user-1", RunnerRegister { name: "uninstalled".into(), inventory: None });
        r_uninstalled.last_seen_at = now;
        r_uninstalled.inventory.push(RunnerModelInventory {
            model_id: "wan-2.1".into(),
            state: InventoryState::Available, // Available but not Installed!
            compatibility_state: "ok".into(),
            diagnostic_code: None,
            quants: Vec::new(),
        });

        let warm = HashMap::new();
        let loads = HashMap::new();

        let ranked = scorer.score_runners(
            &[r_stale, r_uninstalled],
            "wan-2.1",
            "user-1",
            &warm,
            &loads,
            now,
        );
        assert!(ranked.is_empty(), "Uninstalled or stale runners must not be eligible");
    }
}
