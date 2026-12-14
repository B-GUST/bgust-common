//! Dynamic service registry with encrypted-at-rest storage.
//!
//! Services resolve a free port at startup (`bind_available`) and self-register
//! their real endpoint into a shared registry file. The file is encrypted with
//! the session master key (see `crate::secrets`) so a plain `cat` reveals
//! nothing. When no master key is available (e.g. local dev without a session),
//! the store transparently falls back to a plaintext JSON file.

use crate::secrets::SecretsManager;
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ServiceRegistration {
    pub name: String,
    pub base_url: String,
    #[serde(default)]
    pub health_path: String,
    #[serde(default)]
    pub openapi_path: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub pid: Option<u32>,
    #[serde(default)]
    pub started_at: String,
}

impl ServiceRegistration {
    pub fn health_url(&self) -> String {
        format!("{}{}", self.base_url, self.health_path)
    }

    pub fn openapi_url(&self) -> String {
        format!("{}{}", self.base_url, self.openapi_path)
    }
}

/// Try to bind `preferred`, walking upward through `range` ports until one is
/// free. Returns the first port that binds (listener dropped immediately, so the
/// caller is responsible for binding its real socket on the returned port).
///
/// Returns `Err` when `range == 0` or none of the ports in
/// `preferred..preferred.saturating_add(range)` can be bound.
pub fn try_bind_available(preferred: u16, range: u16) -> Result<u16> {
    for port in preferred..preferred.saturating_add(range) {
        if TcpListener::bind(("127.0.0.1", port)).is_ok()
            || TcpListener::bind(("0.0.0.0", port)).is_ok()
        {
            return Ok(port);
        }
    }
    Err(anyhow!(
        "no free TCP port in {}..{}",
        preferred,
        preferred.saturating_add(range)
    ))
}

/// Backward-compatible wrapper: falls back to `preferred` when the whole range
/// is exhausted. See [`try_bind_available`] for the error-reporting variant.
pub fn bind_available(preferred: u16, range: u16) -> u16 {
    try_bind_available(preferred, range).unwrap_or(preferred)
}

/// Central registry file path (`.bgust/registry.enc` by default).
pub fn default_registry_file() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".bgust/ecosystem.registry.enc")
}

/// Monotonic per-process counter used to build unique staging files (see
/// [`RegistryStore::write`]).
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// How many times a writer retries the cooperative lock before giving up.
const LOCK_MAX_ATTEMPTS: u32 = 10;

/// Cooperative RAII lock guarding the read-modify-write cycle of the registry
/// file across processes.
///
/// The lock is a `<registry>.lock` file created exclusively with
/// `create_new(true)`. Holding the guard means "I own the registry"; dropping
/// it removes the file, so even a panic mid-cycle cannot leave the registry
/// locked for later runs.
struct RegistryLock {
    path: PathBuf,
}

impl RegistryLock {
    fn acquire(target: &Path) -> Result<RegistryLock> {
        let path = PathBuf::from(format!("{}.lock", target.display()));
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).ok();
        }
        for attempt in 0..LOCK_MAX_ATTEMPTS {
            match fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(_held) => return Ok(RegistryLock { path }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    let backoff_ms = (10u64 << attempt.min(3)).min(100);
                    std::thread::sleep(Duration::from_millis(backoff_ms));
                }
                Err(err) => {
                    return Err(anyhow!(
                        "creating registry lockfile {}: {err}",
                        path.display()
                    ))
                }
            }
        }
        Err(anyhow!(
            "registry busy: could not acquire {} after {} attempts (remove it if a previous run crashed)",
            path.display(),
            LOCK_MAX_ATTEMPTS
        ))
    }
}

impl Drop for RegistryLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Encrypted-at-rest registry store. Safe to clone; each instance reads the
/// current file on every access.
#[derive(Clone, Debug)]
pub struct RegistryStore {
    path: PathBuf,
    manager: Option<SecretsManager>,
}

impl RegistryStore {
    /// Build a store over the default path, using the session key if available.
    pub fn default() -> Self {
        Self::new(default_registry_file(), SecretsManager::from_env().and_then(|r| r.ok()))
    }

    pub fn new(path: PathBuf, manager: Option<SecretsManager>) -> Self {
        Self { path, manager }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// True when writes will be encrypted at rest.
    pub fn is_encrypted(&self) -> bool {
        self.manager.is_some()
    }

    pub fn list(&self) -> Result<Vec<ServiceRegistration>> {
        self.read().map(|reg| reg.services)
    }

    pub fn get(&self, name: &str) -> Result<Option<ServiceRegistration>> {
        Ok(self
            .list()?
            .into_iter()
            .find(|s| s.name.eq_ignore_ascii_case(name)))
    }

    /// Insert or update a registration and persist atomically.
    pub fn register(&self, entry: ServiceRegistration) -> Result<()> {
        let _lock = RegistryLock::acquire(&self.path)?;
        let mut current = self.read()?;
        current.services.retain(|s| s.name != entry.name);
        current.services.push(entry);
        current.updated_at = now_iso();
        self.write(&current)
    }

    pub fn unregister(&self, name: &str) -> Result<()> {
        let _lock = RegistryLock::acquire(&self.path)?;
        let mut current = self.read()?;
        current.services.retain(|s| s.name != name);
        current.updated_at = now_iso();
        self.write(&current)
    }

    pub fn clear(&self) -> Result<()> {
        let _lock = RegistryLock::acquire(&self.path)?;
        let mut current = self.read()?;
        current.services.clear();
        current.updated_at = now_iso();
        self.write(&current)
    }

    fn read(&self) -> Result<RegistryFile> {
        if !self.path.exists() {
            return Ok(RegistryFile::empty());
        }
        let raw = fs::read(&self.path)?;
        if raw.is_empty() {
            return Ok(RegistryFile::empty());
        }
        let bytes = if self.is_encrypted() {
            let blob = crate::secrets::read_encrypted_blob(&self.path).context("reading encrypted registry")?;
            let manager = self.manager.as_ref().ok_or_else(|| anyhow!("no key for encrypted registry"))?;
            manager.decrypt_blob(&blob)?
        } else if raw.len() >= 5 && &raw[0..5] == b"BGST1" {
            // Registry was written encrypted in a prior session but no key is
            // available now; do not attempt to parse ciphertext.
            return Ok(RegistryFile::empty());
        } else {
            raw
        };
        serde_json::from_slice(&bytes).with_context(|| "parsing registry file")
    }

    fn write(&self, registry: &RegistryFile) -> Result<()> {
        if let Some(dir) = self.path.parent() {
            fs::create_dir_all(dir).ok();
        }
        let bytes = serde_json::to_vec_pretty(registry).context("serializing registry")?;

        // Unique staging file per process + counter: concurrent writers must
        // never share a temp path, otherwise one clobbers the other before the
        // atomic rename below. Kept next to the target so `rename` stays atomic.
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let file_name = self
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "registry".to_string());
        let tmp = self
            .path
            .with_file_name(format!("{}.{}.{}.tmp", file_name, std::process::id(), seq));

        let staged: Result<()> = (|| {
            if let Some(manager) = &self.manager {
                manager.encrypt_file(&tmp, &bytes)?;
            } else {
                fs::write(&tmp, &bytes)?;
            }
            fs::rename(&tmp, &self.path)?;
            Ok(())
        })();
        if staged.is_err() {
            fs::remove_file(&tmp).ok();
        }
        staged
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RegistryFile {
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub services: Vec<ServiceRegistration>,
}

impl RegistryFile {
    fn empty() -> Self {
        RegistryFile {
            updated_at: now_iso(),
            services: Vec::new(),
        }
    }
}

fn now_iso() -> String {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_else(|_| "0".to_string())
}

/// Convenience builder used by microservice mains to self-register with a
/// dynamically allocated port.
pub fn register_service(
    name: &str,
    base_url: &str,
    health_path: &str,
    openapi_path: &str,
    description: &str,
    tags: &[&str],
) -> Result<()> {
    let store = RegistryStore::default();
    store.register(ServiceRegistration {
        name: name.to_string(),
        base_url: base_url.to_string(),
        health_path: health_path.to_string(),
        openapi_path: openapi_path.to_string(),
        description: description.to_string(),
        tags: tags.iter().map(|s| s.to_string()).collect(),
        pid: std::process::id().into(),
        started_at: now_iso(),
    })
}

/// Emit the registry as JSON (used by `bgustcli status`).
pub fn registry_to_json(store: &RegistryStore) -> Result<serde_json::Value> {
    let reg = store
        .read()
        .map_err(|e| anyhow!("registry unavailable: {e}"))?;
    Ok(json!({
        "updated_at": reg.updated_at,
        "encrypted": store.is_encrypted(),
        "services": reg.services,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_available_returns_preferred_when_free() {
        let port = bind_available(33000, 100);
        assert!(port >= 33000 && port < 33100);
    }

    #[test]
    fn plaintext_store_roundtrip() {
        let path = std::env::temp_dir().join(format!("bgust-reg-{}", uuid::Uuid::new_v4()));
        let store = RegistryStore::new(path.clone(), None);
        store
            .register(ServiceRegistration {
                name: "bgustflow".into(),
                base_url: "http://127.0.0.1:5005".into(),
                health_path: "/health".into(),
                openapi_path: "/api/openapi.json".into(),
                description: "flow engine".into(),
                tags: vec!["flow".into()],
                pid: Some(42),
                started_at: "0".into(),
            })
            .unwrap();
        let got = store.get("bgustflow").unwrap().unwrap();
        assert_eq!(got.base_url, "http://127.0.0.1:5005");
        fs::remove_file(&path).ok();
    }

    #[test]
    fn encrypted_store_roundtrip() {
        let dir = std::env::temp_dir().join(format!("bgust-reg-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let key_file = dir.join("master.key.enc");
        crate::secrets::init_master_key("test", &key_file).unwrap();
        let mgr = crate::secrets::SecretsManager::unlock("test", &key_file).unwrap();
        let path = dir.join("registry.enc");
        let store = RegistryStore::new(path.clone(), Some(mgr));
        store
            .register(ServiceRegistration {
                name: "bgustsimulator".into(),
                base_url: "http://127.0.0.1:8002".into(),
                health_path: "/health".into(),
                openapi_path: "/api/openapi.json".into(),
                description: "sim".into(),
                tags: vec!["sim".into()],
                pid: None,
                started_at: "0".into(),
            })
            .unwrap();
        let raw = fs::read(&path).unwrap();
        assert_eq!(raw.windows(6).any(|w| w == b"bgusts"), false);
        let got = store.get("bgustsimulator").unwrap().unwrap();
        assert_eq!(got.description, "sim");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn try_bind_available_errors_when_range_is_zero() {
        assert!(try_bind_available(34000, 0).is_err());
    }

    #[test]
    fn try_bind_available_errors_when_preferred_port_is_taken() {
        let taken = TcpListener::bind(("0.0.0.0", 0)).unwrap();
        let port = taken.local_addr().unwrap().port();
        assert!(try_bind_available(port, 1).is_err());
    }

    #[test]
    fn try_bind_available_returns_a_free_port() {
        let port = try_bind_available(33200, 100).unwrap();
        assert!((33200..33300).contains(&port));
    }

    #[test]
    fn concurrent_registers_keep_both_services() {
        let dir = std::env::temp_dir().join(format!("bgust-reg-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("registry.enc");
        let mut handles = Vec::new();
        for (name, port) in [("svc-a", 5005u16), ("svc-b", 5006u16)] {
            let path = path.clone();
            handles.push(std::thread::spawn(move || {
                // Each thread builds its own store instance, mirroring two
                // microservice processes racing on the same registry file.
                let store = RegistryStore::new(path, None);
                for _ in 0..25 {
                    store
                        .register(ServiceRegistration {
                            name: name.to_string(),
                            base_url: format!("http://127.0.0.1:{port}"),
                            health_path: "/health".into(),
                            openapi_path: "/api/openapi.json".into(),
                            description: "concurrent".into(),
                            tags: vec![],
                            pid: None,
                            started_at: "0".into(),
                        })
                        .unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        let store = RegistryStore::new(path.clone(), None);
        let services = store.list().unwrap();
        assert_eq!(services.len(), 2);
        assert!(services.iter().any(|s| s.name == "svc-a"));
        assert!(services.iter().any(|s| s.name == "svc-b"));
        for svc in &services {
            assert!(svc.base_url.starts_with("http://127.0.0.1:"));
        }
        // RAII: the cooperative lock must never outlive the call.
        assert!(!dir.join("registry.enc.lock").exists());
        fs::remove_dir_all(&dir).ok();
    }
}
