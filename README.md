# `bgust-common`

[![Crates.io](https://img.shields.io/crates/v/bgust-common.svg)](https://crates.io/crates/bgust-common) [![Docs.rs](https://docs.rs/bgust-common/badge.svg)](https://docs.rs/bgust-common) [![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](./LICENSE) [![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org) [![GitHub](https://img.shields.io/badge/github-B--GUST%2Fbgust-common-181717.svg)](https://github.com/B-GUST/bgust-common) [![Docs](https://img.shields.io/badge/docs-mdBook-blue.svg)](https://bgustops.com/docs)

**Shared domain types, JWT authentication middleware, AES-GCM/Argon2 cryptographic primitives, configuration helpers, and OpenTelemetry tracing utilities for the B-GUST Ecosystem.**

---

## Features

- **JWT Auth Middleware (`axum` + `tower`)** — Reusable bearer token extraction, claims validation, and role guards across all microservices.
- **Cryptography & Zeroize** — `AES-256-GCM`, `Argon2id`, `SHA-256`, and `zeroize` memory scrubbing for encrypted local vaults.
- **Unified Configuration & Ports** — Standardized environment variable helpers and default service port registries.
- **Structured Telemetry** — `tracing` + `tracing-subscriber` env-filter initialization and `utoipa` OpenAPI schema derives.

## Installation

```bash
cargo add bgust-common
```

## Quickstart

```rust
use bgust_common::config::env_or;

let port = env_or("BGUST_PORT", "8080");
println!("Starting service on port {port}");
```

## Attributions & Credits

Built with open-source Rust crates from the community:
- [`axum`](https://github.com/tokio-rs/axum) & [`tower-http`](https://github.com/tower-rs/tower-http) (MIT)
- [`jsonwebtoken`](https://github.com/Keats/jsonwebtoken) (MIT)
- [`RustCrypto`](https://github.com/RustCrypto) (`aes-gcm`, `argon2`, `sha2`, `zeroize` — MIT / Apache-2.0)
- [`tracing`](https://github.com/tokio-rs/tracing) & [`utoipa`](https://github.com/juhaku/utoipa) (MIT / Apache-2.0)

---

## Contributing

Contributions from the open-source community are warmly welcome!

1. Fork this repository and create a branch (`git checkout -b feat/your-improvement`).
2. Run formatting, linting, and tests before opening a PR:
   ```bash
   cargo fmt --check
   CARGO_BUILD_JOBS=2 cargo clippy -j 2 --all-targets
   CARGO_BUILD_JOBS=2 cargo test -j 2
   ```
3. Follow the guidelines in [`CONTRIBUTING.md`](./CONTRIBUTING.md) and never commit `.env` files, credentials, or binary model weights.
4. Open a Pull Request describing **why** the change matters, **what** changed, and **how** it was tested.

---

## License

Licensed under the **Apache License 2.0**. See [`LICENSE`](./LICENSE).
