//! Portable hardware-profile configuration for the B-GUST ecosystem
//! (D019, step 0.2).
//!
//! [`BgustProfile`] maps a deployment onto concrete hardware: compute device,
//! memory budgets, thread count, model quantization, the directory where model
//! weights live, and the endpoints of the backing services. Profiles come
//! from a small, portable `bgust.toml` file (see `bgust.toml.example` at the
//! crate root) and can be overridden through environment variables, so the
//! same configuration travels between machines without hardcoded personal
//! paths.
//!
//! Resolution precedence, highest first:
//!
//! 1. Environment: `BGUST_PROFILE`, `BGUST_DEVICE`, `BGUST_VRAM_MIB`,
//!    `BGUST_RAM_MIB`, `MODELS_DIR`, `SURREALDB_ENDPOINT`, `MINIO_ENDPOINT`.
//! 2. Explicit keys in the `[profile]` section of the TOML file.
//! 3. Built-in defaults of the selected [`HardwarePreset`].
//!
//! The TOML subset understood here — sections, key/value pairs, quoted
//! strings, integers and single-line string arrays — is parsed in pure Rust
//! on top of `serde`/`serde_json` (no `toml` crate), so the crate compiles
//! 100% offline.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Name of the portable profile configuration file.
pub const DEFAULT_CONFIG_FILENAME: &str = "bgust.toml";

/// Default SurrealDB endpoint, reused from [`crate::config`] so the ecosystem
/// keeps a single source of truth for canonical endpoints.
const DEFAULT_SURREALDB_ENDPOINT: &str = crate::config::DEFAULT_SURREALDB_ENDPOINT;

/// Default MinIO endpoint (mirrors the fallback of `crate::config::minio_endpoint`).
const DEFAULT_MINIO_ENDPOINT: &str = "http://localhost:9000";

/// Hardware presets defined by D019 step 0.2.
// Variant names follow the design document verbatim; silence the camel-case
// lint for the underscore-bearing labels.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HardwarePreset {
    /// CPU-only machine: no GPU, conservative memory and thread budgets.
    #[serde(rename = "cpu_only")]
    CpuOnly,
    /// Laptop with a ~6 GiB GPU.
    #[serde(rename = "laptop_6gb")]
    Laptop6Gb,
    /// Workstation with a ~16 GiB GPU.
    #[serde(rename = "workstation_16gb")]
    Workstation16Gb,
    /// Server with a ~24 GiB GPU.
    #[serde(rename = "server_24gb")]
    Server24Gb,
    /// Fully user-defined profile (conservative CPU base).
    #[serde(rename = "custom")]
    Custom,
}

impl HardwarePreset {
    /// Canonical TOML/JSON name of the preset.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpu_only",
            Self::Laptop6Gb => "laptop_6gb",
            Self::Workstation16Gb => "workstation_16gb",
            Self::Server24Gb => "server_24gb",
            Self::Custom => "custom",
        }
    }

    /// Parse a preset name as written in `bgust.toml` or `BGUST_PROFILE`.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim() {
            "cpu_only" => Ok(Self::CpuOnly),
            "laptop_6gb" => Ok(Self::Laptop6Gb),
            "workstation_16gb" => Ok(Self::Workstation16Gb),
            "server_24gb" => Ok(Self::Server24Gb),
            "custom" => Ok(Self::Custom),
            other => Err(anyhow!(
                "unknown hardware preset '{other}' (expected one of: cpu_only, laptop_6gb, workstation_16gb, server_24gb, custom)"
            )),
        }
    }
}

/// Compute device targeted by a profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceKind {
    /// CPU backend.
    #[serde(rename = "cpu")]
    Cpu,
    /// NVIDIA GPU via CUDA.
    #[serde(rename = "cuda")]
    Cuda,
}

impl DeviceKind {
    /// Canonical TOML/JSON name of the device.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }

    /// Parse a device name (`"cpu"` or `"cuda"`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim() {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            other => Err(anyhow!("unknown device '{other}' (expected 'cpu' or 'cuda')")),
        }
    }
}

/// Weight quantization used for local models.
// `Q4_0`/`Q8_0` mirror the GGUF quantization labels, underscores included.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quantization {
    /// 4-bit quantization (smallest footprint).
    #[serde(rename = "q4_0")]
    Q4_0,
    /// 8-bit quantization (balanced).
    #[serde(rename = "q8_0")]
    Q8_0,
    /// Full 32-bit floats (no quantization).
    #[serde(rename = "f32")]
    F32,
}

impl Quantization {
    /// Canonical TOML/JSON name of the quantization.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q4_0 => "q4_0",
            Self::Q8_0 => "q8_0",
            Self::F32 => "f32",
        }
    }

    /// Parse a quantization label (`q4_0`, `q8_0` or `f32`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim() {
            "q4_0" => Ok(Self::Q4_0),
            "q8_0" => Ok(Self::Q8_0),
            "f32" => Ok(Self::F32),
            other => Err(anyhow!(
                "unknown quantization '{other}' (expected one of: q4_0, q8_0, f32)"
            )),
        }
    }
}

/// Hardware profile for one B-GUST deployment.
///
/// Build one with [`BgustProfile::from_preset`] (pure, in-memory defaults),
/// [`BgustProfile::load_from_str`] (TOML text), or
/// [`BgustProfile::load_from_path_or_env`] (file discovery plus environment
/// overrides).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BgustProfile {
    /// Preset the profile is based on (informational once fields are set).
    pub preset: HardwarePreset,
    /// Compute device: CPU or CUDA.
    pub device: DeviceKind,
    /// Dedicated GPU memory budget in MiB (0 when there is no GPU).
    pub vram_mib: u64,
    /// System RAM budget in MiB.
    pub ram_mib: u64,
    /// CPU threads reserved for inference/training work (at least 1).
    pub threads: u32,
    /// Quantization of the local model weights.
    pub quant: Quantization,
    /// Root directory for model weights, with `~`, `$HOME`, `${HOME}` and
    /// `$XDG_*` tokens already expanded (see [`expand_path`]). Never a
    /// hardcoded personal path.
    pub models_dir: String,
    /// SurrealDB endpoint (host:port or ws(s):// URL).
    pub surrealdb_endpoint: String,
    /// MinIO endpoint (object store for weights and artifacts).
    pub minio_endpoint: String,
    /// MLflow tracking URL; `None` disables experiment reporting.
    pub mlflow_url: Option<String>,
    /// Microservices the orchestrator should start on this hardware. Names
    /// follow the canonical ports in `crate::config` (`infer`, `ui`, `flow`,
    /// `swarm`, `forge`, `algorithms`, ...).
    pub enabled_services: Vec<String>,
}

impl BgustProfile {
    /// Build the profile from a built-in [`HardwarePreset`].
    ///
    /// The result is fully self-contained: canonical endpoints from
    /// `crate::config`, the XDG-resolved models directory, and preset-specific
    /// memory, thread, quantization and service defaults. `Custom` starts
    /// from the same conservative values as `CpuOnly` but with no services
    /// enabled, expecting the caller to override fields via TOML or env.
    pub fn from_preset(preset: HardwarePreset) -> Self {
        let (device, vram_mib, ram_mib, threads, quant, enabled_services) = match preset {
            HardwarePreset::CpuOnly => (
                DeviceKind::Cpu,
                0,
                8_192,
                4,
                Quantization::Q4_0,
                vec!["infer".to_string()],
            ),
            HardwarePreset::Laptop6Gb => (
                DeviceKind::Cuda,
                6_144,
                16_384,
                8,
                Quantization::Q4_0,
                vec!["infer".to_string(), "ui".to_string()],
            ),
            HardwarePreset::Workstation16Gb => (
                DeviceKind::Cuda,
                16_384,
                32_768,
                16,
                Quantization::Q8_0,
                vec![
                    "infer".to_string(),
                    "ui".to_string(),
                    "flow".to_string(),
                    "swarm".to_string(),
                ],
            ),
            HardwarePreset::Server24Gb => (
                DeviceKind::Cuda,
                24_576,
                65_536,
                32,
                Quantization::Q8_0,
                vec![
                    "infer".to_string(),
                    "ui".to_string(),
                    "flow".to_string(),
                    "swarm".to_string(),
                    "forge".to_string(),
                    "algorithms".to_string(),
                ],
            ),
            HardwarePreset::Custom => (DeviceKind::Cpu, 0, 8_192, 4, Quantization::Q4_0, Vec::new()),
        };
        Self {
            preset,
            device,
            vram_mib,
            ram_mib,
            threads,
            quant,
            models_dir: default_models_dir(),
            surrealdb_endpoint: DEFAULT_SURREALDB_ENDPOINT.to_string(),
            minio_endpoint: DEFAULT_MINIO_ENDPOINT.to_string(),
            mlflow_url: None,
            enabled_services,
        }
    }

    /// Parse a profile from TOML text (see the module docs for the supported
    /// subset and `bgust.toml.example` for a fully documented sample).
    ///
    /// Environment variables are NOT consulted here: this is a pure function
    /// of the input text. Use [`BgustProfile::load_from_path_or_env`] for the
    /// full resolution chain with environment overrides.
    pub fn load_from_str(text: &str) -> Result<Self> {
        let raw = parse_profile_toml(text)?;
        Self::from_raw(raw)
    }

    /// Resolve a profile from a file, the current directory, or the
    /// environment:
    ///
    /// 1. When `path` is provided it is read (fail fast: a provided path that
    ///    cannot be read is an error).
    /// 2. Otherwise `bgust.toml` in the current working directory is tried;
    ///    when it is absent or unreadable, no file values apply.
    /// 3. `BGUST_PROFILE` selects the base preset (overriding any preset
    ///    written in the file); without it the profile starts from the
    ///    conservative `custom` base.
    ///
    /// After the base is built, the environment variables `BGUST_DEVICE`,
    /// `BGUST_VRAM_MIB`, `BGUST_RAM_MIB`, `MODELS_DIR`, `SURREALDB_ENDPOINT`
    /// and `MINIO_ENDPOINT` override the corresponding fields (highest
    /// precedence, so a container can re-target a shared config file).
    /// Empty values are treated as unset; invalid values are errors.
    pub fn load_from_path_or_env(path: Option<&Path>) -> Result<Self> {
        let mut raw = match path {
            Some(path) => {
                let text = std::fs::read_to_string(path).with_context(|| {
                    format!("reading profile file {}", path.display())
                })?;
                parse_profile_toml(&text)?
            }
            None => match std::fs::read_to_string(DEFAULT_CONFIG_FILENAME) {
                Ok(text) => parse_profile_toml(&text)?,
                Err(_) => ProfileToml::default(),
            },
        };
        if let Some(preset) = nonempty_env("BGUST_PROFILE") {
            raw.preset = Some(preset);
        }
        let mut profile = Self::from_raw(raw)?;
        profile.apply_env_overrides()?;
        Ok(profile)
    }

    /// Overlay the explicitly-set TOML fields onto the preset base.
    fn from_raw(raw: ProfileToml) -> Result<Self> {
        let preset = match raw.preset.as_deref() {
            Some(name) => HardwarePreset::parse(name)?,
            None => HardwarePreset::Custom,
        };
        let mut profile = Self::from_preset(preset);
        if let Some(device) = raw.device.as_deref() {
            profile.device = DeviceKind::parse(device)?;
        }
        if let Some(vram_mib) = raw.vram_mib {
            profile.vram_mib = vram_mib;
        }
        if let Some(ram_mib) = raw.ram_mib {
            profile.ram_mib = ram_mib;
        }
        if let Some(threads) = raw.threads {
            profile.threads = threads;
        }
        if let Some(quant) = raw.quant.as_deref() {
            profile.quant = Quantization::parse(quant)?;
        }
        if let Some(models_dir) = raw.models_dir.as_deref() {
            profile.models_dir = expand_path(models_dir);
        }
        if let Some(surrealdb_endpoint) = raw.surrealdb_endpoint {
            profile.surrealdb_endpoint = surrealdb_endpoint;
        }
        if let Some(minio_endpoint) = raw.minio_endpoint {
            profile.minio_endpoint = minio_endpoint;
        }
        profile.mlflow_url = raw.mlflow_url;
        if let Some(enabled_services) = raw.enabled_services {
            profile.enabled_services = enabled_services;
        }
        profile.validate()?;
        Ok(profile)
    }

    /// Apply the environment overrides documented on
    /// [`BgustProfile::load_from_path_or_env`].
    fn apply_env_overrides(&mut self) -> Result<()> {
        if let Some(device) = nonempty_env("BGUST_DEVICE") {
            self.device = DeviceKind::parse(&device)?;
        }
        if let Some(vram_mib) = nonempty_env("BGUST_VRAM_MIB") {
            self.vram_mib = parse_env_u64("BGUST_VRAM_MIB", &vram_mib)?;
        }
        if let Some(ram_mib) = nonempty_env("BGUST_RAM_MIB") {
            self.ram_mib = parse_env_u64("BGUST_RAM_MIB", &ram_mib)?;
        }
        if let Some(models_dir) = nonempty_env("MODELS_DIR") {
            self.models_dir = expand_path(&models_dir);
        }
        if let Some(endpoint) = nonempty_env("SURREALDB_ENDPOINT") {
            self.surrealdb_endpoint = endpoint;
        }
        if let Some(endpoint) = nonempty_env("MINIO_ENDPOINT") {
            self.minio_endpoint = endpoint;
        }
        self.validate()?;
        Ok(())
    }

    /// Invariant checks after every layer (preset, file, env) has been applied.
    fn validate(&self) -> Result<()> {
        if self.threads == 0 {
            bail!("threads must be at least 1");
        }
        if self.models_dir.trim().is_empty() {
            bail!("models_dir must not be empty");
        }
        Ok(())
    }
}

/// Raw (all-optional) view of the `[profile]` section, deserialized with
/// serde so unknown keys and wrong types produce precise errors.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProfileToml {
    preset: Option<String>,
    device: Option<String>,
    vram_mib: Option<u64>,
    ram_mib: Option<u64>,
    threads: Option<u32>,
    quant: Option<String>,
    models_dir: Option<String>,
    surrealdb_endpoint: Option<String>,
    minio_endpoint: Option<String>,
    mlflow_url: Option<String>,
    enabled_services: Option<Vec<String>>,
}

/// Parse TOML text and deserialize its `[profile]` section.
fn parse_profile_toml(text: &str) -> Result<ProfileToml> {
    let root = parse_toml(text)?;
    let section = root
        .into_iter()
        .find(|(name, _)| name == "profile")
        .map(|(_, value)| value)
        .ok_or_else(|| anyhow!("bgust.toml is missing the [profile] section"))?;
    serde_json::from_value(section).context("invalid [profile] section")
}

/// Parse the supported TOML subset into a JSON object tree: one map per
/// `[section]` header, one key/value pair per `key = value` line. Comments
/// (`#`) are honored outside strings; other sections are preserved but
/// ignored by [`parse_profile_toml`].
fn parse_toml(text: &str) -> Result<Map<String, Value>> {
    let mut root: Map<String, Value> = Map::new();
    let mut current: Option<String> = None;

    for (index, raw_line) in text.lines().enumerate() {
        let line_number = index + 1;
        let line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(header) = line.strip_prefix('[') {
            let name = header
                .strip_suffix(']')
                .ok_or_else(|| anyhow!("line {line_number}: section header must end with ']'"))?
                .trim();
            if name.is_empty() || name.contains(['[', ']', '.']) {
                bail!("line {line_number}: unsupported section header (expected a simple section like [profile])");
            }
            if root.contains_key(name) {
                bail!("line {line_number}: duplicate section [{name}]");
            }
            root.insert(name.to_string(), Value::Object(Map::new()));
            current = Some(name.to_string());
            continue;
        }

        let (key, value_part) = split_key_value(line, line_number)?;
        let section_name = current
            .as_deref()
            .ok_or_else(|| anyhow!("line {line_number}: key '{key}' is outside of a section (expected [profile])"))?;
        let section = root
            .get_mut(section_name)
            .expect("section was inserted above");
        let object = section
            .as_object_mut()
            .expect("sections are always objects");
        if object.contains_key(key.as_str()) {
            bail!("line {line_number}: duplicate key '{key}' in section [{section_name}]");
        }
        object.insert(key, parse_value(value_part, line_number)?);
    }
    Ok(root)
}

/// Split a `key = value` line into its bare key and raw value part.
fn split_key_value(line: &str, line_number: usize) -> Result<(String, &str)> {
    let (key, value) = line
        .split_once('=')
        .ok_or_else(|| anyhow!("line {line_number}: expected 'key = value', got '{line}'"))?;
    let key = key.trim();
    if key.is_empty() {
        bail!("line {line_number}: missing key before '='");
    }
    if !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        bail!(
            "line {line_number}: keys must be bare identifiers (letters, digits, '_', '-'), got '{key}'"
        );
    }
    Ok((key.to_string(), value))
}

/// Parse a full value (with nothing but whitespace after it).
fn parse_value(raw: &str, line_number: usize) -> Result<Value> {
    let (value, rest) = parse_value_prefix(raw, line_number)?;
    if !rest.trim().is_empty() {
        bail!(
            "line {line_number}: unexpected text after value: '{}'",
            truncate_for_error(rest.trim())
        );
    }
    Ok(value)
}

/// Parse one value from the start of `raw`, returning it plus the unconsumed
/// remainder. Supported: basic strings, literal strings, integers, and
/// single-line arrays.
fn parse_value_prefix(raw: &str, line_number: usize) -> Result<(Value, &str)> {
    let text = raw.trim_start();
    if text.is_empty() {
        bail!("line {line_number}: missing value after '='");
    }
    if let Some(rest) = text.strip_prefix('"') {
        let (value, rest) = parse_basic_string(rest, line_number)?;
        return Ok((Value::String(value), rest));
    }
    if let Some(rest) = text.strip_prefix('\'') {
        let (value, rest) = parse_literal_string(rest, line_number)?;
        return Ok((Value::String(value), rest));
    }
    if text.starts_with('[') {
        return parse_array(text, line_number);
    }
    if text.starts_with(|c: char| c.is_ascii_digit())
        || text.starts_with('+')
        || text.starts_with('-')
    {
        return parse_integer(text, line_number);
    }
    bail!(
        "line {line_number}: values must be quoted strings, integers, or arrays of strings (got '{}')",
        truncate_for_error(text)
    );
}

/// Parse a basic (double-quoted) TOML string with the escapes `\n`, `\t`,
/// `\r`, `\"` and `\\`. The input starts just after the opening quote.
fn parse_basic_string(text: &str, line_number: usize) -> Result<(String, &str)> {
    let mut value = String::new();
    let mut escaped = false;
    for (offset, ch) in text.char_indices() {
        if escaped {
            let translated = match ch {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                '"' => '"',
                '\\' => '\\',
                _ => bail!(
                    "line {line_number}: unsupported escape '\\{ch}' in string (supported: \\n \\t \\r \\\" \\\\)"
                ),
            };
            value.push(translated);
            escaped = false;
        } else {
            match ch {
                '\\' => escaped = true,
                '"' => return Ok((value, &text[offset + 1..])),
                _ => value.push(ch),
            }
        }
    }
    if escaped {
        bail!("line {line_number}: dangling escape at end of line in string");
    }
    bail!("line {line_number}: unterminated string (missing closing quote)");
}

/// Parse a literal (single-quoted) TOML string: no escapes, first `'` closes.
/// The input starts just after the opening quote.
fn parse_literal_string(text: &str, line_number: usize) -> Result<(String, &str)> {
    match text.find('\'') {
        Some(end) => Ok((text[..end].to_string(), &text[end + 1..])),
        None => bail!("line {line_number}: unterminated literal string (missing closing quote)"),
    }
}

/// Parse a single-line array of values. The input starts at the array's
/// opening `[`; trailing commas and empty arrays are allowed.
fn parse_array(text: &str, line_number: usize) -> Result<(Value, &str)> {
    let mut rest = &text[1..];
    let mut items: Vec<Value> = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix(']') {
            return Ok((Value::Array(items), after));
        }
        if rest.is_empty() {
            bail!("line {line_number}: unterminated array (missing ']')");
        }
        let (item, remainder) = parse_value_prefix(rest, line_number)?;
        items.push(item);
        rest = remainder.trim_start();
        if let Some(after) = rest.strip_prefix(',') {
            rest = after;
        } else if !rest.is_empty() && !rest.starts_with(']') {
            bail!(
                "line {line_number}: expected ',' or ']' inside array, got '{}'",
                truncate_for_error(rest)
            );
        }
        // `]` and end-of-input loop back around (return / unterminated).
    }
}

/// Parse an optionally-signed integer with `_` digit separators. The input is
/// trimmed and known to start with a digit, `+` or `-`.
fn parse_integer(text: &str, line_number: usize) -> Result<(Value, &str)> {
    let bytes = text.as_bytes();
    let mut end = 0;
    if bytes[0] == b'+' || bytes[0] == b'-' {
        end = 1;
    }
    while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'_') {
        end += 1;
    }
    let token = &text[..end];
    let digits: String = token.chars().filter(|c| *c != '_').collect();
    if !digits.chars().any(|c| c.is_ascii_digit()) {
        bail!(
            "line {line_number}: unsupported value '{}'",
            truncate_for_error(token)
        );
    }
    let parsed: i64 = digits
        .parse()
        .map_err(|_| anyhow!("line {line_number}: invalid integer '{token}'"))?;
    Ok((Value::from(parsed), &text[end..]))
}

/// Cut a `#` comment off a line, ignoring `#` characters inside string
/// literals (an unterminated quote is left for the value parser to reject).
fn strip_comment(line: &str) -> &str {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    for (offset, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_basic {
            match ch {
                '\\' => escaped = true,
                '"' => in_basic = false,
                _ => {}
            }
            continue;
        }
        if in_literal {
            if ch == '\'' {
                in_literal = false;
            }
            continue;
        }
        match ch {
            '"' => in_basic = true,
            '\'' => in_literal = true,
            '#' => return &line[..offset],
            _ => {}
        }
    }
    line
}

/// First ~12 characters of a value, for error messages.
fn truncate_for_error(text: &str) -> String {
    text.chars().take(12).collect()
}

/// Expand portable path tokens in `input`:
///
/// - a leading `~` (bare or `~/…`) resolves to `$HOME`,
/// - `$HOME` / `${HOME}`,
/// - `$XDG_DATA_HOME`, `$XDG_CACHE_HOME` and `$XDG_CONFIG_HOME`, falling back
///   to their XDG Base Directory defaults (`~/.local/share`, `~/.cache`,
///   `~/.config`) when unset or relative (the XDG spec only honors absolute
///   values).
///
/// Tokens whose variable is unavailable (e.g. `$HOME` with no `HOME`) are left
/// untouched so the misconfiguration stays visible. The function is
/// string-only: it never touches the filesystem, and it is idempotent.
pub fn expand_path(input: &str) -> String {
    let input = input.trim();
    let input = strip_home_prefix(input);
    expand_env_tokens(&input)
}

/// Replace a leading `~` with `$HOME` (when set).
fn strip_home_prefix(input: &str) -> String {
    if input == "~" {
        return match nonempty_env("HOME") {
            Some(home) => strip_trailing_slash(&home),
            None => input.to_string(),
        };
    }
    match input.strip_prefix("~/") {
        Some(rest) => match nonempty_env("HOME") {
            Some(home) => format!("{}/{}", strip_trailing_slash(&home), rest),
            None => input.to_string(),
        },
        None => input.to_string(),
    }
}

/// Replace every `$NAME` / `${NAME}` token with its resolved value.
fn expand_env_tokens(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(dollar) = rest.find('$') {
        output.push_str(&rest[..dollar]);
        let after = &rest[dollar + 1..];
        let (token, name, remainder) = split_env_token(after);
        let resolved = name.as_deref().and_then(resolve_env_token);
        match resolved {
            Some(value) => output.push_str(&value),
            None => output.push_str(&format!("${token}")),
        }
        rest = remainder;
    }
    output.push_str(rest);
    output
}

/// Split the text after a `$` into (raw token text, variable name, remainder).
fn split_env_token(after: &str) -> (String, Option<String>, &str) {
    if let Some(body) = after.strip_prefix('{') {
        return match body.find('}') {
            Some(end) => (
                format!("{{{}}}", &body[..end]),
                Some(body[..end].to_string()),
                &body[end + 1..],
            ),
            None => (format!("{{{body}"), None, ""),
        };
    }
    let end = after
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(after.len());
    let name = &after[..end];
    if name.is_empty() {
        (String::new(), None, after)
    } else {
        (name.to_string(), Some(name.to_string()), &after[end..])
    }
}

/// Resolve one `$NAME` token to its value, when available.
fn resolve_env_token(name: &str) -> Option<String> {
    match name {
        "HOME" => nonempty_env("HOME"),
        "XDG_DATA_HOME" => xdg_dir("XDG_DATA_HOME", ".local/share"),
        "XDG_CACHE_HOME" => xdg_dir("XDG_CACHE_HOME", ".cache"),
        "XDG_CONFIG_HOME" => xdg_dir("XDG_CONFIG_HOME", ".config"),
        _ => None,
    }
}

/// Resolve an XDG variable: its absolute value when set, otherwise
/// `$HOME/<default_suffix>` (per the XDG Base Directory spec).
fn xdg_dir(var: &str, default_suffix: &str) -> Option<String> {
    if let Ok(value) = std::env::var(var) {
        if value.starts_with('/') {
            return Some(strip_trailing_slash(&value));
        }
    }
    nonempty_env("HOME").map(|home| format!("{}/{}", strip_trailing_slash(&home), default_suffix))
}

/// Default models directory: `$XDG_DATA_HOME/bgust/models`, falling back to
/// `~/.local/share/bgust/models` per the XDG spec, and `./models` (matching
/// `crate::config::models_dir`) when no `HOME` is available. Never a
/// hardcoded personal path.
fn default_models_dir() -> String {
    match nonempty_env("HOME") {
        Some(_) => expand_path("$XDG_DATA_HOME/bgust/models"),
        None => "./models".to_string(),
    }
}

/// `HOME`-style value with a trailing `/` removed (kept as `/` when the whole
/// value is slashes, so `HOME = "/"` still round-trips).
fn strip_trailing_slash(path: &str) -> String {
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() {
        "/".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Read an environment variable, treating empty/whitespace values as unset.
fn nonempty_env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|value| !value.trim().is_empty())
}

/// Parse an unsigned MiB value from an environment variable.
fn parse_env_u64(key: &str, raw: &str) -> Result<u64> {
    raw.trim()
        .parse::<u64>()
        .map_err(|_| anyhow!("{key} must be an unsigned integer (MiB), got '{raw}'"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Deterministic `HOME` for path assertions (never a personal path).
    const TEST_HOME: &str = "/tmp/bgust-profile-test-home";

    /// Run `body` holding the environment lock, with `vars` applied (None
    /// removes the variable) and restored afterwards. Tests that also need a
    /// different working directory must change it inside `body` (the lock is
    /// already held — do not call this helper again from within).
    fn with_envs<F: FnOnce()>(vars: &[(&str, Option<&str>)], body: F) {
        let _guard: MutexGuard<'static, ()> = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let saved: Vec<(&str, Option<String>)> = vars
            .iter()
            .map(|&(key, _)| (key, std::env::var(key).ok()))
            .collect();
        for &(key, value) in vars {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
        body();
        for (key, value) in saved {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    /// Deterministic profile environment: pinned `HOME`, no XDG overrides, no
    /// BGUST overrides — plus whatever `extra` requests.
    fn with_profile_envs<F: FnOnce()>(extra: &[(&str, Option<&str>)], body: F) {
        let mut vars: Vec<(&str, Option<&str>)> = vec![
            ("HOME", Some(TEST_HOME)),
            ("XDG_DATA_HOME", None),
            ("XDG_CACHE_HOME", None),
            ("XDG_CONFIG_HOME", None),
            ("BGUST_PROFILE", None),
            ("BGUST_DEVICE", None),
            ("BGUST_VRAM_MIB", None),
            ("BGUST_RAM_MIB", None),
            ("MODELS_DIR", None),
            ("SURREALDB_ENDPOINT", None),
            ("MINIO_ENDPOINT", None),
        ];
        vars.extend_from_slice(extra);
        with_envs(&vars, body);
    }

    /// Scratch directory under the system temp dir, unique per test.
    fn make_temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bgust-profile-test-{}-{name}",
            std::process::id()
        ));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).expect("creating scratch dir");
        dir
    }

    /// Write a throwaway `bgust.toml` into a scratch directory.
    fn write_temp_config(name: &str, contents: &str) -> std::path::PathBuf {
        let dir = make_temp_dir(name);
        let file = dir.join(DEFAULT_CONFIG_FILENAME);
        std::fs::write(&file, contents).expect("writing scratch config");
        file
    }

    fn expected_default_models_dir() -> String {
        format!("{TEST_HOME}/.local/share/bgust/models")
    }

    // ------------------------------------------------------------------
    // Presets
    // ------------------------------------------------------------------

    #[test]
    fn preset_cpu_only_defaults() {
        with_profile_envs(&[], || {
            let p = BgustProfile::from_preset(HardwarePreset::CpuOnly);
            assert_eq!(p.preset, HardwarePreset::CpuOnly);
            assert_eq!(p.device, DeviceKind::Cpu);
            assert_eq!(p.vram_mib, 0);
            assert_eq!(p.ram_mib, 8_192);
            assert_eq!(p.threads, 4);
            assert_eq!(p.quant, Quantization::Q4_0);
            assert_eq!(p.models_dir, expected_default_models_dir());
            assert_eq!(p.surrealdb_endpoint, "127.0.0.1:8001");
            assert_eq!(p.minio_endpoint, "http://localhost:9000");
            assert_eq!(p.mlflow_url, None);
            assert_eq!(p.enabled_services, vec!["infer".to_string()]);
        });
    }

    #[test]
    fn preset_laptop_6gb_defaults() {
        with_profile_envs(&[], || {
            let p = BgustProfile::from_preset(HardwarePreset::Laptop6Gb);
            assert_eq!(p.preset, HardwarePreset::Laptop6Gb);
            assert_eq!(p.device, DeviceKind::Cuda);
            assert_eq!(p.vram_mib, 6_144);
            assert_eq!(p.ram_mib, 16_384);
            assert_eq!(p.threads, 8);
            assert_eq!(p.quant, Quantization::Q4_0);
            assert_eq!(p.enabled_services, vec!["infer".to_string(), "ui".to_string()]);
        });
    }

    #[test]
    fn preset_workstation_16gb_defaults() {
        with_profile_envs(&[], || {
            let p = BgustProfile::from_preset(HardwarePreset::Workstation16Gb);
            assert_eq!(p.preset, HardwarePreset::Workstation16Gb);
            assert_eq!(p.device, DeviceKind::Cuda);
            assert_eq!(p.vram_mib, 16_384);
            assert_eq!(p.ram_mib, 32_768);
            assert_eq!(p.threads, 16);
            assert_eq!(p.quant, Quantization::Q8_0);
            assert_eq!(
                p.enabled_services,
                vec![
                    "infer".to_string(),
                    "ui".to_string(),
                    "flow".to_string(),
                    "swarm".to_string()
                ]
            );
        });
    }

    #[test]
    fn preset_server_24gb_defaults() {
        with_profile_envs(&[], || {
            let p = BgustProfile::from_preset(HardwarePreset::Server24Gb);
            assert_eq!(p.preset, HardwarePreset::Server24Gb);
            assert_eq!(p.device, DeviceKind::Cuda);
            assert_eq!(p.vram_mib, 24_576);
            assert_eq!(p.ram_mib, 65_536);
            assert_eq!(p.threads, 32);
            assert_eq!(p.quant, Quantization::Q8_0);
            assert_eq!(
                p.enabled_services,
                vec![
                    "infer".to_string(),
                    "ui".to_string(),
                    "flow".to_string(),
                    "swarm".to_string(),
                    "forge".to_string(),
                    "algorithms".to_string()
                ]
            );
        });
    }

    #[test]
    fn preset_custom_starts_conservative_and_empty() {
        with_profile_envs(&[], || {
            let p = BgustProfile::from_preset(HardwarePreset::Custom);
            assert_eq!(p.preset, HardwarePreset::Custom);
            assert_eq!(p.device, DeviceKind::Cpu);
            assert_eq!(p.vram_mib, 0);
            assert_eq!(p.ram_mib, 8_192);
            assert_eq!(p.threads, 4);
            assert_eq!(p.quant, Quantization::Q4_0);
            assert_eq!(p.enabled_services, Vec::<String>::new());
        });
    }

    #[test]
    fn preset_names_roundtrip_and_serde_names_match() {
        for preset in [
            HardwarePreset::CpuOnly,
            HardwarePreset::Laptop6Gb,
            HardwarePreset::Workstation16Gb,
            HardwarePreset::Server24Gb,
            HardwarePreset::Custom,
        ] {
            assert_eq!(HardwarePreset::parse(preset.as_str()).unwrap(), preset);
        }
        assert_eq!(HardwarePreset::CpuOnly.as_str(), "cpu_only");
        assert_eq!(HardwarePreset::Laptop6Gb.as_str(), "laptop_6gb");
        assert_eq!(
            serde_json::to_value(HardwarePreset::Laptop6Gb).unwrap(),
            Value::String("laptop_6gb".to_string())
        );
        assert_eq!(DeviceKind::parse("cuda").unwrap(), DeviceKind::Cuda);
        assert_eq!(DeviceKind::Cuda.as_str(), "cuda");
        assert_eq!(
            serde_json::to_value(DeviceKind::Cpu).unwrap(),
            Value::String("cpu".to_string())
        );
        assert_eq!(Quantization::parse("q8_0").unwrap(), Quantization::Q8_0);
        assert_eq!(Quantization::F32.as_str(), "f32");
        assert_eq!(
            serde_json::to_value(Quantization::Q8_0).unwrap(),
            Value::String("q8_0".to_string())
        );
    }

    // ------------------------------------------------------------------
    // TOML parsing
    // ------------------------------------------------------------------

    const FULL_TOML: &str = r#"
[profile]
preset = "workstation_16gb"
device = "cuda"
vram_mib = 12_288
ram_mib = 24_576
threads = 12
quant = "q8_0"
models_dir = "~/.bgust/models"
surrealdb_endpoint = "127.0.0.1:8001"
minio_endpoint = "http://minio.internal:9000"
mlflow_url = "http://mlflow.internal:5000"
enabled_services = ["infer", "ui", "flow"]
"#;

    #[test]
    fn load_from_str_parses_full_document() {
        with_profile_envs(&[], || {
            let p = BgustProfile::load_from_str(FULL_TOML).unwrap();
            assert_eq!(p.preset, HardwarePreset::Workstation16Gb);
            assert_eq!(p.device, DeviceKind::Cuda);
            assert_eq!(p.vram_mib, 12_288);
            assert_eq!(p.ram_mib, 24_576);
            assert_eq!(p.threads, 12);
            assert_eq!(p.quant, Quantization::Q8_0);
            assert_eq!(p.models_dir, format!("{TEST_HOME}/.bgust/models"));
            assert_eq!(p.surrealdb_endpoint, "127.0.0.1:8001");
            assert_eq!(p.minio_endpoint, "http://minio.internal:9000");
            assert_eq!(p.mlflow_url, Some("http://mlflow.internal:5000".to_string()));
            assert_eq!(
                p.enabled_services,
                vec!["infer".to_string(), "ui".to_string(), "flow".to_string()]
            );
        });
    }

    #[test]
    fn load_from_str_overlays_explicit_keys_on_preset_base() {
        with_profile_envs(&[], || {
            let p = BgustProfile::load_from_str(
                "[profile]\npreset = \"laptop_6gb\"\nvram_mib = 4096\nquant = \"f32\"\n",
            )
            .unwrap();
            // Overridden keys win:
            assert_eq!(p.vram_mib, 4096);
            assert_eq!(p.quant, Quantization::F32);
            // Unset keys inherit the preset base:
            assert_eq!(p.device, DeviceKind::Cuda);
            assert_eq!(p.threads, 8);
            assert_eq!(p.enabled_services, vec!["infer".to_string(), "ui".to_string()]);
        });
    }

    #[test]
    fn load_from_str_without_preset_uses_custom_base() {
        with_profile_envs(&[], || {
            let p = BgustProfile::load_from_str("[profile]\nthreads = 2\n").unwrap();
            assert_eq!(p.preset, HardwarePreset::Custom);
            assert_eq!(p.device, DeviceKind::Cpu);
            assert_eq!(p.threads, 2);
            let empty_section = BgustProfile::load_from_str("[profile]\n").unwrap();
            assert_eq!(empty_section.preset, HardwarePreset::Custom);
        });
    }

    #[test]
    fn load_from_str_rejects_unknown_key() {
        with_profile_envs(&[], || {
            let err =
                BgustProfile::load_from_str("[profile]\ndevice = \"cpu\"\nvrma_mib = 1\n").unwrap_err();
            assert!(format!("{err:?}").contains("unknown field"), "got: {err:?}");
        });
    }

    #[test]
    fn load_from_str_rejects_key_outside_section() {
        with_profile_envs(&[], || {
            let err = BgustProfile::load_from_str("device = \"cpu\"\n").unwrap_err();
            assert!(format!("{err:?}").contains("outside of a section"), "got: {err:?}");
        });
    }

    #[test]
    fn load_from_str_rejects_missing_profile_section() {
        with_profile_envs(&[], || {
            let err = BgustProfile::load_from_str("[metrics]\nenabled = \"yes\"\n").unwrap_err();
            assert!(format!("{err:?}").contains("missing the [profile] section"), "got: {err:?}");
            let empty = BgustProfile::load_from_str("").unwrap_err();
            assert!(format!("{empty:?}").contains("missing the [profile] section"));
        });
    }

    #[test]
    fn load_from_str_rejects_invalid_enum_values() {
        with_profile_envs(&[], || {
            let err = BgustProfile::load_from_str("[profile]\ndevice = \"tpu\"\n").unwrap_err();
            assert!(format!("{err:?}").contains("unknown device"), "got: {err:?}");
            let err = BgustProfile::load_from_str("[profile]\nquant = \"q6_k\"\n").unwrap_err();
            assert!(format!("{err:?}").contains("unknown quantization"), "got: {err:?}");
            let err = BgustProfile::load_from_str("[profile]\npreset = \"laptop\"\n").unwrap_err();
            assert!(format!("{err:?}").contains("unknown hardware preset"), "got: {err:?}");
        });
    }

    #[test]
    fn load_from_str_rejects_negative_integer() {
        with_profile_envs(&[], || {
            let err = BgustProfile::load_from_str("[profile]\nvram_mib = -8\n").unwrap_err();
            let msg = format!("{err:?}");
            assert!(
                msg.contains("invalid value") || msg.contains("invalid type"),
                "got: {msg}"
            );
        });
    }

    #[test]
    fn load_from_str_rejects_duplicate_key_and_section() {
        with_profile_envs(&[], || {
            let err =
                BgustProfile::load_from_str("[profile]\nthreads = 2\nthreads = 3\n").unwrap_err();
            assert!(format!("{err:?}").contains("duplicate key 'threads'"), "got: {err:?}");
            let err = BgustProfile::load_from_str("[profile]\n[profile]\n").unwrap_err();
            assert!(format!("{err:?}").contains("duplicate section [profile]"), "got: {err:?}");
        });
    }

    #[test]
    fn load_from_str_rejects_trailing_text_after_value() {
        with_profile_envs(&[], || {
            let err = BgustProfile::load_from_str("[profile]\ndevice = \"cpu\" oops\n").unwrap_err();
            assert!(format!("{err:?}").contains("unexpected text after value"), "got: {err:?}");
        });
    }

    #[test]
    fn load_from_str_rejects_unterminated_string() {
        with_profile_envs(&[], || {
            let err = BgustProfile::load_from_str("[profile]\ndevice = \"cpu\n").unwrap_err();
            assert!(format!("{err:?}").contains("unterminated string"), "got: {err:?}");
            let err = BgustProfile::load_from_str("[profile]\nmodels_dir = '/opt\n").unwrap_err();
            assert!(format!("{err:?}").contains("unterminated literal string"), "got: {err:?}");
        });
    }

    #[test]
    fn load_from_str_rejects_unquoted_value() {
        with_profile_envs(&[], || {
            let err = BgustProfile::load_from_str("[profile]\ndevice = cpu\n").unwrap_err();
            assert!(format!("{err:?}").contains("must be quoted"), "got: {err:?}");
        });
    }

    #[test]
    fn parse_accepts_comments_and_hash_inside_strings() {
        with_profile_envs(&[], || {
            let text = r#"
# full-line comment
[profile] # trailing comment on the section header
preset = "laptop_6gb"   # inline comment
minio_endpoint = "http://localhost:9000#bucket"  # hash inside the string
"#;
            let p = BgustProfile::load_from_str(text).unwrap();
            assert_eq!(p.preset, HardwarePreset::Laptop6Gb);
            assert_eq!(p.minio_endpoint, "http://localhost:9000#bucket");
        });
    }

    #[test]
    fn parse_accepts_literal_strings_arrays_and_underscores() {
        with_profile_envs(&[], || {
            let first = BgustProfile::load_from_str(
                "[profile]\nmodels_dir = '/opt/bgust models'\nram_mib = 1_024\n",
            )
            .unwrap();
            assert_eq!(first.models_dir, "/opt/bgust models");
            assert_eq!(first.ram_mib, 1_024);

            let second =
                BgustProfile::load_from_str("[profile]\nenabled_services = [ \"a\" , \"b\" , ]\n")
                    .unwrap();
            assert_eq!(second.enabled_services, vec!["a".to_string(), "b".to_string()]);

            let third = BgustProfile::load_from_str("[profile]\nenabled_services = []\n").unwrap();
            assert!(third.enabled_services.is_empty());
        });
    }

    #[test]
    fn validation_rejects_zero_threads_and_empty_models_dir() {
        with_profile_envs(&[], || {
            let err = BgustProfile::load_from_str("[profile]\nthreads = 0\n").unwrap_err();
            assert!(format!("{err:?}").contains("threads must be at least 1"), "got: {err:?}");
            let err = BgustProfile::load_from_str("[profile]\nmodels_dir = \"\"\n").unwrap_err();
            assert!(format!("{err:?}").contains("models_dir must not be empty"), "got: {err:?}");
        });
    }

    // ------------------------------------------------------------------
    // Path expansion
    // ------------------------------------------------------------------

    #[test]
    fn expand_path_home_variants() {
        with_profile_envs(&[], || {
            assert_eq!(expand_path("~"), TEST_HOME);
            assert_eq!(expand_path("~/models"), format!("{TEST_HOME}/models"));
            assert_eq!(expand_path("$HOME/models"), format!("{TEST_HOME}/models"));
            assert_eq!(expand_path("${HOME}/models"), format!("{TEST_HOME}/models"));
            assert_eq!(expand_path("/opt/models"), "/opt/models");
            assert_eq!(expand_path("relative/models"), "relative/models");
            // Unknown variables pass through untouched.
            assert_eq!(expand_path("$UNKNOWN/models"), "$UNKNOWN/models");
        });
    }

    #[test]
    fn expand_path_xdg_tokens() {
        with_profile_envs(
            &[("XDG_DATA_HOME", Some("/xdg-data"))],
            || {
                assert_eq!(expand_path("$XDG_DATA_HOME/models"), "/xdg-data/models");
                assert_eq!(expand_path("${XDG_DATA_HOME}/models"), "/xdg-data/models");
                assert_eq!(
                    expand_path("$XDG_CACHE_HOME/tmp"),
                    format!("{TEST_HOME}/.cache/tmp")
                );
                assert_eq!(
                    expand_path("$XDG_CONFIG_HOME/conf"),
                    format!("{TEST_HOME}/.config/conf")
                );
            },
        );
    }

    #[test]
    fn expand_path_ignores_relative_xdg_values() {
        with_profile_envs(&[("XDG_DATA_HOME", Some("relative/path"))], || {
            assert_eq!(
                expand_path("$XDG_DATA_HOME/models"),
                format!("{TEST_HOME}/.local/share/models")
            );
        });
    }

    #[test]
    fn expand_path_without_home_leaves_tokens() {
        with_profile_envs(&[("HOME", None)], || {
            assert_eq!(expand_path("~/models"), "~/models");
            assert_eq!(expand_path("~"), "~");
            assert_eq!(expand_path("$HOME/models"), "$HOME/models");
            assert_eq!(expand_path("$XDG_DATA_HOME/models"), "$XDG_DATA_HOME/models");
        });
    }

    #[test]
    fn default_models_dir_follows_xdg_then_home() {
        with_profile_envs(&[], || {
            assert_eq!(default_models_dir(), expected_default_models_dir());
        });
        with_profile_envs(&[("XDG_DATA_HOME", Some("/xdg-data"))], || {
            assert_eq!(default_models_dir(), "/xdg-data/bgust/models");
        });
        with_profile_envs(&[("HOME", None)], || {
            assert_eq!(default_models_dir(), "./models");
        });
    }

    // ------------------------------------------------------------------
    // Environment overrides
    // ------------------------------------------------------------------

    #[test]
    fn env_overrides_win_over_file_and_preset() {
        with_profile_envs(
            &[
                ("BGUST_PROFILE", Some("cpu_only")),
                ("BGUST_DEVICE", Some("cuda")),
                ("BGUST_VRAM_MIB", Some("1024")),
                ("BGUST_RAM_MIB", Some("2048")),
                ("MODELS_DIR", Some("~/m")),
                ("SURREALDB_ENDPOINT", Some("surreal.internal:8001")),
                ("MINIO_ENDPOINT", Some("http://minio.internal:9000")),
            ],
            || {
                let file = write_temp_config(
                    "env-overrides",
                    "[profile]\npreset = \"workstation_16gb\"\nmodels_dir = \"/opt/file-models\"\n",
                );
                let p = BgustProfile::load_from_path_or_env(Some(file.as_path())).unwrap();
                // BGUST_PROFILE beats the preset written in the file:
                assert_eq!(p.preset, HardwarePreset::CpuOnly);
                assert_eq!(p.device, DeviceKind::Cuda);
                assert_eq!(p.vram_mib, 1024);
                assert_eq!(p.ram_mib, 2048);
                // MODELS_DIR (expanded) beats the file value:
                assert_eq!(p.models_dir, format!("{TEST_HOME}/m"));
                assert_eq!(p.surrealdb_endpoint, "surreal.internal:8001");
                assert_eq!(p.minio_endpoint, "http://minio.internal:9000");
                // Not overridden anywhere: inherited from the cpu_only base.
                assert_eq!(p.threads, 4);
                assert_eq!(p.enabled_services, vec!["infer".to_string()]);
                std::fs::remove_dir_all(file.parent().unwrap()).ok();
            },
        );
    }

    #[test]
    fn invalid_env_overrides_are_errors() {
        with_profile_envs(&[("BGUST_DEVICE", Some("tpu"))], || {
            let err = BgustProfile::load_from_path_or_env(None).unwrap_err();
            assert!(format!("{err:?}").contains("unknown device"), "got: {err:?}");
        });
        with_profile_envs(&[("BGUST_VRAM_MIB", Some("not-a-number"))], || {
            let err = BgustProfile::load_from_path_or_env(None).unwrap_err();
            assert!(format!("{err:?}").contains("BGUST_VRAM_MIB"), "got: {err:?}");
        });
        with_profile_envs(&[("BGUST_PROFILE", Some("bogus"))], || {
            let err = BgustProfile::load_from_path_or_env(None).unwrap_err();
            assert!(format!("{err:?}").contains("unknown hardware preset"), "got: {err:?}");
        });
    }

    #[test]
    fn empty_env_overrides_are_ignored() {
        with_profile_envs(
            &[("BGUST_DEVICE", Some(""))],
            || {
                let file =
                    write_temp_config("empty-env", "[profile]\ndevice = \"cuda\"\nthreads = 3\n");
                let p = BgustProfile::load_from_path_or_env(Some(file.as_path())).unwrap();
                assert_eq!(p.device, DeviceKind::Cuda);
                assert_eq!(p.threads, 3);
                std::fs::remove_dir_all(file.parent().unwrap()).ok();
            },
        );
    }

    #[test]
    fn env_preset_without_file_selects_preset() {
        with_profile_envs(&[("BGUST_PROFILE", Some("server_24gb"))], || {
            let dir = make_temp_dir("env-preset");
            let previous = std::env::current_dir().expect("current dir");
            std::env::set_current_dir(&dir).expect("chdir into scratch dir");
            let result = BgustProfile::load_from_path_or_env(None);
            std::env::set_current_dir(previous).expect("restoring cwd");
            let p = result.expect("loading profile from env");
            assert_eq!(p.preset, HardwarePreset::Server24Gb);
            assert_eq!(p.device, DeviceKind::Cuda);
            assert_eq!(p.vram_mib, 24_576);
            assert_eq!(p.threads, 32);
            std::fs::remove_dir_all(&dir).ok();
        });
    }

    // ------------------------------------------------------------------
    // load_from_path_or_env
    // ------------------------------------------------------------------

    #[test]
    fn load_from_path_or_env_reads_explicit_file() {
        with_profile_envs(&[], || {
            let file = write_temp_config(
                "explicit-path",
                "[profile]\npreset = \"workstation_16gb\"\nmodels_dir = \"/opt/ws-models\"\n",
            );
            let p = BgustProfile::load_from_path_or_env(Some(file.as_path())).unwrap();
            assert_eq!(p.preset, HardwarePreset::Workstation16Gb);
            assert_eq!(p.device, DeviceKind::Cuda);
            assert_eq!(p.models_dir, "/opt/ws-models");
            std::fs::remove_dir_all(file.parent().unwrap()).ok();
        });
    }

    #[test]
    fn load_from_path_or_env_missing_explicit_file_errors() {
        with_profile_envs(&[], || {
            let missing = std::path::PathBuf::from("/nonexistent-bgust/bgust.toml");
            let err = BgustProfile::load_from_path_or_env(Some(missing.as_path())).unwrap_err();
            assert!(format!("{err:?}").contains("reading profile file"), "got: {err:?}");
        });
    }

    #[test]
    fn load_from_path_or_env_reads_cwd_config_when_path_is_none() {
        with_profile_envs(&[], || {
            let dir = make_temp_dir("cwd-config");
            std::fs::write(
                dir.join(DEFAULT_CONFIG_FILENAME),
                "[profile]\npreset = \"laptop_6gb\"\nthreads = 6\n",
            )
            .expect("writing scratch config");
            let previous = std::env::current_dir().expect("current dir");
            std::env::set_current_dir(&dir).expect("chdir into scratch dir");
            let result = BgustProfile::load_from_path_or_env(None);
            std::env::set_current_dir(previous).expect("restoring cwd");
            let p = result.expect("loading profile from cwd");
            assert_eq!(p.preset, HardwarePreset::Laptop6Gb);
            assert_eq!(p.threads, 6);
            assert_eq!(p.device, DeviceKind::Cuda);
            std::fs::remove_dir_all(&dir).ok();
        });
    }

    #[test]
    fn load_from_path_or_env_without_file_or_env_uses_custom_base() {
        with_profile_envs(&[], || {
            let dir = make_temp_dir("no-config");
            let previous = std::env::current_dir().expect("current dir");
            std::env::set_current_dir(&dir).expect("chdir into scratch dir");
            let result = BgustProfile::load_from_path_or_env(None);
            std::env::set_current_dir(previous).expect("restoring cwd");
            let p = result.expect("loading default profile");
            assert_eq!(p.preset, HardwarePreset::Custom);
            assert_eq!(p.device, DeviceKind::Cpu);
            assert_eq!(p.threads, 4);
            assert_eq!(p.enabled_services, Vec::<String>::new());
            assert_eq!(p.models_dir, expected_default_models_dir());
            std::fs::remove_dir_all(&dir).ok();
        });
    }

    // ------------------------------------------------------------------
    // Guards
    // ------------------------------------------------------------------

    #[test]
    fn example_config_file_parses_and_matches_documented_values() {
        with_profile_envs(&[], || {
            let example = std::fs::read_to_string(format!(
                "{}/bgust.toml.example",
                env!("CARGO_MANIFEST_DIR")
            ))
            .expect("bgust.toml.example must exist at the crate root");
            let p = BgustProfile::load_from_str(&example)
                .unwrap_or_else(|err| panic!("bgust.toml.example must parse: {err:?}"));
            assert_eq!(p.preset, HardwarePreset::Laptop6Gb);
            assert_eq!(p.device, DeviceKind::Cuda);
            assert_eq!(p.vram_mib, 6_144);
            assert_eq!(p.ram_mib, 16_384);
            assert_eq!(p.threads, 8);
            assert_eq!(p.quant, Quantization::Q4_0);
            assert_eq!(p.models_dir, expected_default_models_dir());
            assert_eq!(p.surrealdb_endpoint, "127.0.0.1:8001");
            assert_eq!(p.minio_endpoint, "http://localhost:9000");
            assert_eq!(p.mlflow_url, None);
            assert_eq!(p.enabled_services, vec!["infer".to_string(), "ui".to_string()]);
        });
    }

    #[test]
    fn profile_serde_roundtrip() {
        with_profile_envs(&[], || {
            let mut p = BgustProfile::from_preset(HardwarePreset::Server24Gb);
            p.mlflow_url = Some("http://mlflow.internal:5000".to_string());
            let json = serde_json::to_value(&p).unwrap();
            let restored: BgustProfile = serde_json::from_value(json).unwrap();
            assert_eq!(restored, p);
        });
    }

    #[test]
    fn no_personal_hardcoded_paths_in_sources() {
        // Built from fragments so this test's own source does not contain the
        // literal it checks for.
        let needle = format!("/{}{}", "home", "/august");
        let manifest = env!("CARGO_MANIFEST_DIR");
        for relative in ["src/profile.rs", "src/lib.rs", "bgust.toml.example", "Cargo.toml"] {
            let path = format!("{manifest}/{relative}");
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|err| panic!("reading {path}: {err}"));
            assert!(
                !text.contains(&needle),
                "{relative} must not hardcode personal paths ({needle} found)"
            );
        }
    }
}
