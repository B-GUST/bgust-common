use std::path::PathBuf;
use tower_http::cors::{CorsLayer, Any};

// ---------------------------------------------------------------------------
// Canonical ecosystem ports & endpoints (single source of truth).
// Resolves the historical 8000/8080 port collisions across the ecosystem;
// every service derives its defaults from these constants.
// ---------------------------------------------------------------------------

pub const DEFAULT_FORGE_PORT: u16 = 8080;
pub const DEFAULT_SERVER_PORT: u16 = 3000;
pub const DEFAULT_INFER_PORT: u16 = 8000;
pub const DEFAULT_LLAMA_SERVER_URL: &str = "http://127.0.0.1:8085";
pub const DEFAULT_ALGORITHMS_PORT: u16 = 8088;
pub const DEFAULT_SIMULATOR_PORT: u16 = 8002;
pub const DEFAULT_SCRAPER_PORT: u16 = 5002;
pub const DEFAULT_FLOW_PORT: u16 = 5005;
pub const DEFAULT_SWARM_PORT: u16 = 5006;
pub const DEFAULT_UI_PORT: u16 = 3001;
pub const DEFAULT_SURREALDB_ENDPOINT: &str = "127.0.0.1:8001";

/// Read a TCP port from the environment, falling back to `default` when the
/// variable is absent or not a valid `u16`.
pub fn port_or(key: &str, default: u16) -> u16 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u16>().ok())
        .unwrap_or(default)
}

/// Base URL of the llama.cpp inference server (`LLAMA_SERVER_URL`).
pub fn llama_server_url() -> String {
    env_or("LLAMA_SERVER_URL", DEFAULT_LLAMA_SERVER_URL)
}

pub fn env_or_panic(key: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| {
        panic!("{} must be set in production", key)
    })
}

pub fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

pub fn models_dir() -> PathBuf {
    let dir = std::env::var("MODELS_DIR").unwrap_or_else(|_| "./models".to_string());
    let path = PathBuf::from(dir);
    if !path.exists() {
        std::fs::create_dir_all(&path).ok();
    }
    path
}

pub fn data_dir() -> PathBuf {
    let dir = std::env::var("DATA_DIR").unwrap_or_else(|_| "./data".to_string());
    let path = PathBuf::from(dir);
    if !path.exists() {
        std::fs::create_dir_all(&path).ok();
    }
    path
}

pub fn resolve_model_path(relative: &str) -> PathBuf {
    models_dir().join(relative)
}

pub fn resolve_data_path(relative: &str) -> PathBuf {
    data_dir().join(relative)
}

pub fn surreal_endpoint() -> String {
    env_or("SURREALDB_ENDPOINT", DEFAULT_SURREALDB_ENDPOINT)
}

pub fn surreal_user() -> String {
    env_or("SURREALDB_USER", "root")
}

pub fn surreal_pass() -> String {
    env_or("SURREALDB_PASS", "root")
}

pub fn surreal_namespace() -> String {
    env_or("SURREALDB_NS", "bgust")
}

pub fn surreal_database() -> String {
    env_or("SURREALDB_DB", "ecosystem")
}

pub fn redpanda_endpoint() -> String {
    env_or("REDPANDA_ENDPOINT", "localhost:9094")
}

pub fn minio_endpoint() -> String {
    env_or("MINIO_ENDPOINT", "http://localhost:9000")
}

pub fn minio_access_key() -> String {
    env_or("MINIO_ACCESS_KEY", "minioadmin")
}

pub fn minio_secret_key() -> String {
    env_or("MINIO_SECRET_KEY", "minioadmin")
}

pub fn mlflow_endpoint() -> String {
    env_or("MLFLOW_ENDPOINT", "http://localhost:5000")
}

pub fn allowed_origins() -> Vec<String> {
    let raw = env_or("ALLOWED_ORIGINS", "http://localhost:3000");
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

pub fn service_api_key() -> Option<String> {
    std::env::var("SERVICE_API_KEY").ok()
}

pub fn danger_accept_invalid_certs() -> bool {
    let val = env_or("DANGER_ACCEPT_INVALID_CERTS", "false");
    val == "true" || val == "1"
}

pub fn tls_config() -> Option<(String, String)> {
    let cert = std::env::var("TLS_CERT_PATH").ok()?;
    let key = std::env::var("TLS_KEY_PATH").ok()?;
    Some((cert, key))
}

/// Fail-closed AES key provisioning: the key MUST come from the environment.
///
/// `AES_ENCRYPTION_KEY` must be exactly 64 hexadecimal characters (32 bytes)
/// and must not be the all-zero key. Anything else is rejected — there is no
/// insecure fallback.
pub fn aes_encryption_key() -> anyhow::Result<String> {
    let raw = std::env::var("AES_ENCRYPTION_KEY").map_err(|_| {
        anyhow::anyhow!("AES_ENCRYPTION_KEY is not set; refusing to fall back to an insecure key")
    })?;
    validate_aes_key(&raw)
}

/// Validate a 32-byte hex-encoded AES key (see [`aes_encryption_key`]).
fn validate_aes_key(raw: &str) -> anyhow::Result<String> {
    if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        anyhow::bail!("AES_ENCRYPTION_KEY must be exactly 64 hexadecimal characters (32 bytes)");
    }
    if raw.bytes().all(|b| b == b'0') {
        anyhow::bail!("AES_ENCRYPTION_KEY must not be the all-zero key");
    }
    Ok(raw.to_string())
}

pub fn cors_layer() -> CorsLayer {
    let origins = allowed_origins();
    if origins.is_empty() || origins == vec!["*"] {
        CorsLayer::permissive()
    } else {
        let mut layer = CorsLayer::new()
            .allow_methods(Any)
            .allow_headers(Any);
        for origin in &origins {
            if origin == "*" {
                return CorsLayer::permissive();
            }
        }
        let origins: Vec<axum::http::HeaderValue> = origins.iter()
            .filter_map(|o| o.parse().ok())
            .collect();
        if !origins.is_empty() {
            layer = layer.allow_origin(origins);
        }
        layer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Serialize tests that mutate the process environment so they cannot race
    /// each other, and restore the previous value so other tests are unaffected.
    fn with_env<F: FnOnce()>(key: &str, value: Option<&str>, body: F) {
        let _guard: MutexGuard<'static, ()> = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let saved = std::env::var(key).ok();
        match value {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
        body();
        match saved {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
    }

    #[test]
    fn aes_encryption_key_rejects_missing_env() {
        with_env("AES_ENCRYPTION_KEY", None, || {
            assert!(aes_encryption_key().is_err());
        });
    }

    #[test]
    fn aes_encryption_key_rejects_invalid_length() {
        assert!(validate_aes_key("").is_err());
        assert!(validate_aes_key("a1b2c3").is_err());
        let sixty_three = format!("{}a", "a1".repeat(31));
        assert_eq!(sixty_three.len(), 63);
        assert!(validate_aes_key(&sixty_three).is_err());
        let sixty_five = format!("{}0", "a1".repeat(32));
        assert_eq!(sixty_five.len(), 65);
        assert!(validate_aes_key(&sixty_five).is_err());
    }

    #[test]
    fn aes_encryption_key_rejects_non_hex() {
        let non_hex = format!("zz{}", "a1".repeat(31));
        assert_eq!(non_hex.len(), 64);
        assert!(validate_aes_key(&non_hex).is_err());
    }

    #[test]
    fn aes_encryption_key_rejects_all_zero_key() {
        assert!(validate_aes_key(&"0".repeat(64)).is_err());
    }

    #[test]
    fn aes_encryption_key_accepts_valid_hex_keys() {
        let key = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        assert_eq!(key.len(), 64);
        assert_eq!(validate_aes_key(key).unwrap(), key);
        let upper = "A1B2C3D4E5F60718293A4B5C6D7E8F90A1B2C3D4E5F60718293A4B5C6D7E8F90";
        assert_eq!(validate_aes_key(upper).unwrap(), upper);
        let barely = format!("{}1", "0".repeat(63));
        assert_eq!(validate_aes_key(&barely).unwrap(), barely);
    }

    #[test]
    fn aes_encryption_key_reads_env_and_still_validates() {
        let key = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0";
        with_env("AES_ENCRYPTION_KEY", Some(key), || {
            assert_eq!(aes_encryption_key().unwrap(), key);
        });
        let zeros = "0".repeat(64);
        with_env("AES_ENCRYPTION_KEY", Some(zeros.as_str()), || {
            assert!(aes_encryption_key().is_err());
        });
    }

    #[test]
    fn canonical_port_constants_are_stable() {
        assert_eq!(DEFAULT_FORGE_PORT, 8080);
        assert_eq!(DEFAULT_SERVER_PORT, 3000);
        assert_eq!(DEFAULT_INFER_PORT, 8000);
        assert_eq!(DEFAULT_ALGORITHMS_PORT, 8088);
        assert_eq!(DEFAULT_SIMULATOR_PORT, 8002);
        assert_eq!(DEFAULT_SCRAPER_PORT, 5002);
        assert_eq!(DEFAULT_FLOW_PORT, 5005);
        assert_eq!(DEFAULT_SWARM_PORT, 5006);
        assert_eq!(DEFAULT_UI_PORT, 3001);
        assert_eq!(DEFAULT_LLAMA_SERVER_URL, "http://127.0.0.1:8085");
        assert_eq!(DEFAULT_SURREALDB_ENDPOINT, "127.0.0.1:8001");
    }

    #[test]
    fn port_or_honours_env_and_falls_back_to_default() {
        with_env("BGUST_TEST_PORT", None, || {
            assert_eq!(port_or("BGUST_TEST_PORT", 5005), 5005);
        });
        with_env("BGUST_TEST_PORT", Some("6001"), || {
            assert_eq!(port_or("BGUST_TEST_PORT", 5005), 6001);
        });
        with_env("BGUST_TEST_PORT", Some(" 6002 "), || {
            assert_eq!(port_or("BGUST_TEST_PORT", 5005), 6002);
        });
        with_env("BGUST_TEST_PORT", Some("not-a-port"), || {
            assert_eq!(port_or("BGUST_TEST_PORT", 5005), 5005);
        });
        with_env("BGUST_TEST_PORT", Some("70000"), || {
            assert_eq!(port_or("BGUST_TEST_PORT", 5005), 5005);
        });
    }

    #[test]
    fn llama_server_url_honours_env_and_falls_back_to_default() {
        with_env("LLAMA_SERVER_URL", None, || {
            assert_eq!(llama_server_url(), DEFAULT_LLAMA_SERVER_URL);
        });
        with_env("LLAMA_SERVER_URL", Some("http://10.0.0.5:9000"), || {
            assert_eq!(llama_server_url(), "http://10.0.0.5:9000");
        });
    }
}
