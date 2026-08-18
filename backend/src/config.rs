use std::env;

#[derive(Debug, Clone)]
pub struct Config {
    pub bind_addr: String,
    pub mongodb_uri: Option<String>,
    pub database_name: String,
    pub allow_test_auth: bool,
    pub firebase_project_id: Option<String>,
    pub firebase_jwks_uri: Option<String>,
    /// Explicit CORS allowlist. When empty, CORS is disabled entirely (no
    /// wildcard). Populated from a comma-separated `RTI_CORS_ALLOW_ORIGINS`.
    pub cors_allow_origins: Vec<String>,
    /// Max accepted HTTP request body bytes on control-plane routes.
    pub max_body_bytes: usize,
    /// Ceiling for the long-poll timeout requested by a runner.
    pub max_poll_timeout_ms: u64,
    pub runner_poll_timeout_ms: u64,
    pub job_max_attempts: u32,
    pub receipt_max_attempts: u32,
}

fn env_str(key: &str) -> Option<String> {
    env::var(key).ok().filter(|s| !s.is_empty())
}

fn env_bool(key: &str) -> bool {
    env::var(key)
        .map(|v| v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

impl Config {
    pub fn from_env() -> Self {
        let max_poll_timeout_ms = env_bounded("RTI_MAX_POLL_TIMEOUT_MS", 30_000u64, 100, 30_000);
        Config {
            bind_addr: env_str("RTI_BIND_ADDR").unwrap_or_else(|| "0.0.0.0:8080".to_string()),
            mongodb_uri: env_str("RTI_MONGODB_URI"),
            database_name: env_str("RTI_MONGODB_DB").unwrap_or_else(|| "rti".to_string()),
            allow_test_auth: env_bool("RTI_ALLOW_TEST_AUTH"),
            firebase_project_id: env_str("RTI_FIREBASE_PROJECT_ID"),
            firebase_jwks_uri: env_str("RTI_FIREBASE_JWKS_URI"),
            cors_allow_origins: env_list("RTI_CORS_ALLOW_ORIGINS"),
            max_body_bytes: env_bounded("RTI_MAX_BODY_BYTES", 256 * 1024usize, 1024, 1024 * 1024),
            max_poll_timeout_ms,
            runner_poll_timeout_ms: env_bounded(
                "RTI_RUNNER_POLL_TIMEOUT_MS",
                20_000u64,
                0,
                max_poll_timeout_ms,
            ),
            job_max_attempts: env_bounded("RTI_JOB_MAX_ATTEMPTS", 5u32, 1, 20),
            receipt_max_attempts: env_bounded("RTI_RECEIPT_MAX_ATTEMPTS", 5u32, 1, 20),
        }
    }

    pub fn test() -> Self {
        Config {
            bind_addr: "127.0.0.1:0".to_string(),
            mongodb_uri: None,
            database_name: "rti_test".to_string(),
            allow_test_auth: true,
            firebase_project_id: None,
            firebase_jwks_uri: None,
            cors_allow_origins: Vec::new(),
            max_body_bytes: 256 * 1024,
            max_poll_timeout_ms: 500,
            runner_poll_timeout_ms: 100,
            job_max_attempts: 3,
            receipt_max_attempts: 3,
        }
    }
}

/// Reads a numeric environment variable and clamps the parsed value into
/// `[min, max]`, falling back to `default` (itself delivered unchanged) when the
/// variable is missing or unparseable. This bounds control-plane limits so a
/// zero/huge/malformed value cannot defeat the configured ceiling or floor.
fn env_bounded<T>(key: &str, default: T, min: T, max: T) -> T
where
    T: std::str::FromStr + PartialOrd + Copy,
{
    let value = env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default);
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

fn env_list(key: &str) -> Vec<String> {
    env::var(key)
        .ok()
        .map(|v| {
            v.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Sets the given environment variables, runs `f`, and restores the previous
    /// values. All environment-dependent tests hold the process-wide `ENV_LOCK`
    /// so they cannot race with one another.
    fn with_env(settings: &[(&str, &str)], f: impl FnOnce()) {
        let _guard = ENV_LOCK.lock().unwrap();
        let prev: Vec<(String, Option<String>)> = settings
            .iter()
            .map(|(k, _)| (k.to_string(), std::env::var(k).ok()))
            .collect();
        for (k, v) in settings {
            std::env::set_var(k, v);
        }
        f();
        for (k, v) in prev {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }

    #[test]
    fn bounds_low_env_values() {
        with_env(
            &[
                ("RTI_MAX_BODY_BYTES", "0"),
                ("RTI_MAX_POLL_TIMEOUT_MS", "0"),
                ("RTI_RUNNER_POLL_TIMEOUT_MS", "0"),
                ("RTI_JOB_MAX_ATTEMPTS", "0"),
                ("RTI_RECEIPT_MAX_ATTEMPTS", "0"),
            ],
            || {
                let c = Config::from_env();
                assert_eq!(c.max_body_bytes, 1024);
                assert_eq!(c.max_poll_timeout_ms, 100);
                assert_eq!(c.runner_poll_timeout_ms, 0);
                assert_eq!(c.job_max_attempts, 1);
                assert_eq!(c.receipt_max_attempts, 1);
            },
        );
    }

    #[test]
    fn bounds_high_env_values() {
        with_env(
            &[
                ("RTI_MAX_BODY_BYTES", "9000000"),
                ("RTI_MAX_POLL_TIMEOUT_MS", "100000000"),
                ("RTI_RUNNER_POLL_TIMEOUT_MS", "99999"),
                ("RTI_JOB_MAX_ATTEMPTS", "9999"),
                ("RTI_RECEIPT_MAX_ATTEMPTS", "9999"),
            ],
            || {
                let c = Config::from_env();
                assert_eq!(c.max_body_bytes, 1024 * 1024);
                assert_eq!(c.max_poll_timeout_ms, 30_000);
                assert_eq!(c.runner_poll_timeout_ms, 30_000);
                assert_eq!(c.job_max_attempts, 20);
                assert_eq!(c.receipt_max_attempts, 20);
            },
        );
    }
}
