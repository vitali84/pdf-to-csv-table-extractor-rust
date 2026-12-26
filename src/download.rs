//! Verified HTTPS asset downloader with SHA-256 checking, byte caps, atomic writes, and file locking.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use etcetera::BaseStrategy as _;
use hex::ToHex;
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;
use ureq::ResponseExt;
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

use crate::error::{PdfToCsvError, Result};

const DOWNLOAD_CHUNK_BYTES: usize = 64 * 1024;
const CONNECT_TIMEOUT_SECS: u64 = 30;
const READ_TIMEOUT_SECS: u64 = 60;
const GLOBAL_TIMEOUT_SECS: u64 = 300;
const MAX_REDIRECTS: u32 = 10;
const WIN_FS_RETRY_DELAYS_MS: [u64; 5] = [10, 20, 40, 80, 160];

fn is_retryable_fs_error(err: &std::io::Error) -> bool {
    if err.kind() == std::io::ErrorKind::PermissionDenied {
        return true;
    }
    #[cfg(windows)]
    {
        // ERROR_ACCESS_DENIED (5), ERROR_SHARING_VIOLATION (32), ERROR_LOCK_VIOLATION (33)
        matches!(err.raw_os_error(), Some(5 | 32 | 33))
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn retry_fs_op_with_delays<T, F>(delays_ms: &[u64], mut op: F) -> std::io::Result<T>
where
    F: FnMut() -> std::io::Result<T>,
{
    for &delay_ms in delays_ms {
        match op() {
            Ok(v) => return Ok(v),
            Err(err) if is_retryable_fs_error(&err) => {
                if delay_ms > 0 {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                }
            }
            Err(err) => return Err(err),
        }
    }
    op()
}

/// Atomically persist `tmp` to `dest`, retrying transient Windows `PermissionDenied` / sharing locks.
pub(crate) fn persist_file_with_retry(
    mut tmp: NamedTempFile,
    dest: &Path,
) -> std::io::Result<File> {
    for &delay_ms in &WIN_FS_RETRY_DELAYS_MS {
        match tmp.persist(dest) {
            Ok(file) => return Ok(file),
            Err(persist_err) if is_retryable_fs_error(&persist_err.error) => {
                tmp = persist_err.file;
                std::thread::sleep(Duration::from_millis(delay_ms));
            }
            Err(persist_err) => return Err(persist_err.error),
        }
    }
    tmp.persist(dest).map_err(|err| err.error)
}

/// Rename `src` to `dst`, retrying transient Windows `PermissionDenied` / sharing locks.
pub(crate) fn rename_with_retry(src: &Path, dst: &Path) -> std::io::Result<()> {
    retry_fs_op_with_delays(&WIN_FS_RETRY_DELAYS_MS, || fs::rename(src, dst))
}

/// Remove `path` if present (`Ok(false)` when absent), retrying transient Windows `PermissionDenied` locks.
pub(crate) fn remove_file_with_retry(path: &Path) -> std::io::Result<bool> {
    retry_fs_op_with_delays(&WIN_FS_RETRY_DELAYS_MS, || match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    })
}

fn parse_env_bool(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes"
    )
}

/// Return `true` when offline mode is enabled via `PDF2CSV_OFFLINE` or `DOCRECAST_OFFLINE`.
pub fn is_offline_mode() -> bool {
    if let Ok(val) = std::env::var("PDF2CSV_OFFLINE")
        && !val.trim().is_empty()
    {
        return parse_env_bool(&val);
    }
    if let Ok(val) = std::env::var("DOCRECAST_OFFLINE")
        && !val.trim().is_empty()
    {
        return parse_env_bool(&val);
    }
    false
}

/// Compute the lowercase hex SHA-256 digest of an existing file via streaming reads.
pub fn sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(DOWNLOAD_CHUNK_BYTES, file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; DOWNLOAD_CHUNK_BYTES];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().encode_hex::<String>())
}

pub(crate) fn validate_sha256_hex(expected_sha256: &str) -> Result<String> {
    let clean = expected_sha256.trim().to_ascii_lowercase();
    if clean.len() != 64 || !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "expected a 64-character hex SHA-256 digest, got {expected_sha256:?}"
        )));
    }
    Ok(clean)
}

pub(crate) fn validate_https_url(url: &str) -> Result<()> {
    let trimmed = url.trim();
    if trimmed.is_empty() || !trimmed.to_ascii_lowercase().starts_with("https://") {
        return Err(PdfToCsvError::Security(format!(
            "refusing non-HTTPS download URL: {url:?}"
        )));
    }
    let uri: ureq::http::Uri = trimmed
        .parse()
        .map_err(|err| PdfToCsvError::InvalidConfig(format!("invalid URL {url:?}: {err}")))?;
    if uri.scheme_str() != Some("https") || uri.host().is_none_or(str::is_empty) {
        return Err(PdfToCsvError::Security(format!(
            "refusing invalid or non-HTTPS download URL: {url:?}"
        )));
    }
    Ok(())
}

pub(crate) struct PathLockGuard {
    _in_process_guard: std::sync::MutexGuard<'static, ()>,
    file: File,
}

impl Drop for PathLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn path_mutex_for(canonical_key: &Path) -> &'static Mutex<()> {
    static LOCK_MAP: OnceLock<Mutex<HashMap<PathBuf, &'static Mutex<()>>>> = OnceLock::new();
    let map = LOCK_MAP.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&mtx) = guard.get(canonical_key) {
        return mtx;
    }
    let mtx: &'static Mutex<()> = Box::leak(Box::new(Mutex::new(())));
    guard.insert(canonical_key.to_path_buf(), mtx);
    mtx
}

pub(crate) fn lexical_normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;

    let mut out = PathBuf::new();
    let mut has_root = false;
    let mut normal_depth = 0usize;
    for comp in path.components() {
        match comp {
            Component::Prefix(_) => out.push(comp.as_os_str()),
            Component::RootDir => {
                has_root = true;
                out.push(comp.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if normal_depth > 0 {
                    out.pop();
                    normal_depth -= 1;
                } else if !has_root {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(part) => {
                out.push(part);
                normal_depth += 1;
            }
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn lock_key_for_path(dest: &Path) -> Result<PathBuf> {
    let abs = lexical_normalize_path(&std::path::absolute(dest)?);
    if cfg!(windows) {
        // Avoid opening a Win32 handle via `canonicalize()` on Windows, which collides with
        // concurrent atomic rename/unlink operations on the same directory or model file.
        return Ok(PathBuf::from(abs.to_string_lossy().to_lowercase()));
    }
    let key = match abs.parent() {
        Some(parent) if parent.exists() => match parent.canonicalize() {
            Ok(canon_parent) => match abs.file_name() {
                Some(name) => canon_parent.join(name),
                None => abs,
            },
            Err(_) => abs,
        },
        _ => abs,
    };
    Ok(key)
}

fn sibling_lock_dir(abs_key: &Path) -> Option<PathBuf> {
    abs_key
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(".pdf2csv-locks"))
}

fn user_lock_dir(abs_key: &Path) -> PathBuf {
    let base = if let Ok(xdg_cache) = std::env::var("XDG_CACHE_HOME")
        && !xdg_cache.trim().is_empty()
    {
        crate::runtime::expand_user_path(Path::new(xdg_cache.trim()))
    } else if let Ok(strategy) = etcetera::choose_base_strategy() {
        strategy.cache_dir()
    } else if let Ok(home) = etcetera::home_dir() {
        home.join(".cache")
    } else if let Some(sibling) = sibling_lock_dir(abs_key) {
        return sibling;
    } else {
        return std::env::temp_dir().join(format!(
            "pdf-to-csv-table-extractor-rust-locks-{}",
            std::process::id()
        ));
    };
    base.join("pdf-to-csv-table-extractor-rust").join("locks")
}

fn ensure_private_lock_dir(lock_dir: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(lock_dir)
        && meta.file_type().is_symlink()
    {
        return Err(PdfToCsvError::Security(format!(
            "refusing to use symlinked lock directory: {}",
            lock_dir.display()
        )));
    }
    fs::create_dir_all(lock_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = fs::set_permissions(lock_dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn open_lock_file_in_dir(lock_dir: &Path, key_hash: &str) -> Result<File> {
    ensure_private_lock_dir(lock_dir)?;
    let lock_path = lock_dir.join(format!("{key_hash}.lock"));
    if let Ok(meta) = fs::symlink_metadata(&lock_path)
        && meta.file_type().is_symlink()
    {
        return Err(PdfToCsvError::Security(format!(
            "refusing to open symlinked lock file: {}",
            lock_path.display()
        )));
    }
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(lock_path)?;
    Ok(file)
}

fn open_lock_file_with_fallback(
    primary_dir: &Path,
    fallback_dir: Option<&Path>,
    key_hash: &str,
) -> Result<File> {
    match open_lock_file_in_dir(primary_dir, key_hash) {
        Ok(file) => Ok(file),
        Err(err @ PdfToCsvError::Security(_)) => Err(err),
        Err(primary_err) => {
            if let Some(fb) = fallback_dir
                && fb != primary_dir
                && let Ok(file) = open_lock_file_in_dir(fb, key_hash)
            {
                return Ok(file);
            }
            Err(primary_err)
        }
    }
}

pub(crate) fn acquire_path_lock(dest: &Path) -> Result<PathLockGuard> {
    let key = lock_key_for_path(dest)?;

    let mtx = path_mutex_for(&key);
    let in_process_guard = mtx.lock().unwrap_or_else(|e| e.into_inner());

    let key_hash = Sha256::digest(key.to_string_lossy().as_bytes()).encode_hex::<String>();
    let primary_lock_dir = user_lock_dir(&key);
    let fallback_lock_dir = sibling_lock_dir(&key);
    let file =
        open_lock_file_with_fallback(&primary_lock_dir, fallback_lock_dir.as_deref(), &key_hash)?;
    file.lock()?;

    Ok(PathLockGuard {
        _in_process_guard: in_process_guard,
        file,
    })
}

fn shared_https_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        // Use `ring` to avoid `aws-lc-rs`'s CMake/C build dependencies.
        #[allow(deprecated)]
        let crypto = Arc::new(rustls::crypto::ring::default_provider());
        let tls = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .root_certs(RootCerts::WebPki)
            .unversioned_rustls_crypto_provider(crypto)
            .build();

        ureq::Agent::config_builder()
            .https_only(true)
            .max_redirects(MAX_REDIRECTS)
            .max_redirects_will_error(true)
            .save_redirect_history(true)
            .user_agent("pdf-to-csv-table-extractor")
            .timeout_connect(Some(Duration::from_secs(CONNECT_TIMEOUT_SECS)))
            .timeout_per_read(Some(Duration::from_secs(READ_TIMEOUT_SECS)))
            .timeout_global(Some(Duration::from_secs(GLOBAL_TIMEOUT_SECS)))
            .tls_config(tls)
            .build()
            .new_agent()
    })
}

fn verify_and_persist_stream_unlocked<R: Read>(
    mut reader: R,
    dest: &Path,
    expected_lower: &str,
    max_bytes: u64,
    source_label: &str,
) -> Result<PathBuf> {
    let parent = match dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;

    let mut tmp = NamedTempFile::new_in(parent)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; DOWNLOAD_CHUNK_BYTES];
    let mut total_bytes: u64 = 0;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(n as u64);
        if total_bytes > max_bytes {
            return Err(PdfToCsvError::Security(format!(
                "download for {source_label} exceeded maximum allowed size ({max_bytes} bytes)"
            )));
        }
        hasher.update(&buf[..n]);
        tmp.write_all(&buf[..n])?;
    }

    let actual = hasher.finalize().encode_hex::<String>();
    if actual != expected_lower {
        return Err(PdfToCsvError::ChecksumMismatch(format!(
            "SHA-256 mismatch for {source_label}: expected {expected_lower}, got {actual}"
        )));
    }

    tmp.as_file().sync_all()?;
    persist_file_with_retry(tmp, dest)?;
    Ok(dest.to_path_buf())
}

/// Stream `reader` into a temporary sibling file under `dest`'s parent, enforcing `max_bytes`
/// and `expected_sha256` before atomically persisting into `dest`.
pub fn verify_and_persist_stream<R: Read>(
    reader: R,
    dest: &Path,
    expected_sha256: &str,
    max_bytes: u64,
    source_label: &str,
) -> Result<PathBuf> {
    let expected_lower = validate_sha256_hex(expected_sha256)?;
    let _lock = acquire_path_lock(dest)?;
    verify_and_persist_stream_unlocked(reader, dest, &expected_lower, max_bytes, source_label)
}

pub(crate) fn download_with_agent_unlocked(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    expected_lower: &str,
    max_bytes: u64,
) -> Result<PathBuf> {
    let response = agent.get(url.trim()).call().map_err(|err| match err {
        ureq::Error::RequireHttpsOnly(target) => PdfToCsvError::Security(format!(
            "refusing non-HTTPS redirect target for {url}: {target}"
        )),
        other => PdfToCsvError::Download(format!("failed to download {url}: {other}")),
    })?;

    if let Some(history) = response.get_redirect_history() {
        for hop in history {
            if hop.scheme_str() != Some("https") {
                return Err(PdfToCsvError::Security(format!(
                    "refusing non-HTTPS redirect hop for {url}: {hop}"
                )));
            }
        }
    }

    if let Some(len_val) = response.headers().get(ureq::http::header::CONTENT_LENGTH)
        && let Ok(len_str) = len_val.to_str()
        && let Ok(declared_len) = len_str.trim().parse::<u64>()
        && declared_len > max_bytes
    {
        return Err(PdfToCsvError::Security(format!(
            "download for {url} declared Content-Length {declared_len} exceeding maximum allowed size ({max_bytes} bytes)"
        )));
    }

    let reader = response.into_body().into_reader();
    verify_and_persist_stream_unlocked(reader, dest, expected_lower, max_bytes, url)
}

pub(crate) fn download_with_agent(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    expected_lower: &str,
    max_bytes: u64,
) -> Result<PathBuf> {
    let _lock = acquire_path_lock(dest)?;
    download_with_agent_unlocked(agent, url, dest, expected_lower, max_bytes)
}

fn prepare_verified_download(
    url: &str,
    expected_sha256: &str,
    offline: Option<bool>,
) -> Result<String> {
    validate_https_url(url)?;
    let expected_lower = validate_sha256_hex(expected_sha256)?;
    if offline.unwrap_or_else(is_offline_mode) {
        return Err(PdfToCsvError::OfflineBlocked(format!(
            "network download blocked in offline mode for {url}"
        )));
    }
    Ok(expected_lower)
}

pub(crate) fn download_verified_https_with_options_unlocked(
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    max_bytes: u64,
    offline: Option<bool>,
) -> Result<PathBuf> {
    let expected_lower = prepare_verified_download(url, expected_sha256, offline)?;
    download_with_agent_unlocked(shared_https_agent(), url, dest, &expected_lower, max_bytes)
}

pub(crate) fn download_verified_https_with_options(
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    max_bytes: u64,
    offline: Option<bool>,
) -> Result<PathBuf> {
    let expected_lower = prepare_verified_download(url, expected_sha256, offline)?;
    download_with_agent(shared_https_agent(), url, dest, &expected_lower, max_bytes)
}

/// Download `url` over HTTPS (rejecting any non-HTTPS URL or redirect), enforce `max_bytes`,
/// verify `expected_sha256`, and atomically persist to `dest`.
pub fn download_verified_https_file(
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    max_bytes: u64,
) -> Result<PathBuf> {
    download_verified_https_with_options(url, dest, expected_sha256, max_bytes, None)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ureq::Agent;
    use ureq::config::Config;
    use ureq::http::Uri;
    use ureq::unversioned::resolver::{ResolvedSocketAddrs, Resolver};
    use ureq::unversioned::transport::{
        Buffers, ConnectionDetails, Connector, LazyBuffers, NextTimeout, Transport,
    };

    use super::*;

    #[derive(Debug)]
    struct MockResolver;

    impl Resolver for MockResolver {
        fn resolve(
            &self,
            _uri: &Uri,
            _config: &Config,
            _timeout: NextTimeout,
        ) -> std::result::Result<ResolvedSocketAddrs, ureq::Error> {
            let mut addrs = self.empty();
            addrs.push("127.0.0.1:443".parse().unwrap());
            Ok(addrs)
        }
    }

    #[derive(Debug)]
    struct CannedConnector {
        response_bytes: Vec<u8>,
    }

    #[derive(Debug)]
    struct CannedTransport {
        buffers: LazyBuffers,
        response: Cursor<Vec<u8>>,
    }

    impl Transport for CannedTransport {
        fn buffers(&mut self) -> &mut dyn Buffers {
            &mut self.buffers
        }

        fn transmit_output(
            &mut self,
            _amount: usize,
            _timeout: NextTimeout,
        ) -> std::result::Result<(), ureq::Error> {
            Ok(())
        }

        fn await_input(&mut self, _timeout: NextTimeout) -> std::result::Result<bool, ureq::Error> {
            let remaining = self.response.get_ref().len() - self.response.position() as usize;
            if remaining == 0 {
                return Ok(false);
            }
            let input = self.buffers.input_append_buf();
            let n = self.response.read(input).unwrap_or(0);
            self.buffers.input_appended(n);
            Ok(n > 0)
        }

        fn is_open(&mut self) -> bool {
            (self.response.position() as usize) < self.response.get_ref().len()
        }

        fn is_tls(&self) -> bool {
            true
        }
    }

    impl<In: Transport> Connector<In> for CannedConnector {
        type Out = Box<dyn Transport>;

        fn connect(
            &self,
            _details: &ConnectionDetails,
            _chained: Option<In>,
        ) -> std::result::Result<Option<Self::Out>, ureq::Error> {
            Ok(Some(Box::new(CannedTransport {
                buffers: LazyBuffers::new(16 * 1024, 16 * 1024),
                response: Cursor::new(self.response_bytes.clone()),
            })))
        }
    }

    fn mock_agent(raw_http_response: &[u8]) -> Agent {
        let config = Agent::config_builder()
            .https_only(true)
            .max_redirects(5)
            .max_redirects_will_error(true)
            .save_redirect_history(true)
            .build();
        Agent::with_parts(
            config,
            CannedConnector {
                response_bytes: raw_http_response.to_vec(),
            },
            MockResolver,
        )
    }

    #[test]
    fn ureq_rejects_non_https_redirect_and_cleans_up_failures() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("model.bin");

        let redirect_agent = mock_agent(
            b"HTTP/1.1 302 Found\r\nLocation: http://insecure.example.com/model.bin\r\nContent-Length: 0\r\n\r\n",
        );
        let zeros = "00".repeat(32);
        let err = download_with_agent(
            &redirect_agent,
            "https://mock.local/model.bin",
            &dest,
            &zeros,
            4096,
        )
        .unwrap_err();
        assert!(matches!(err, PdfToCsvError::Security(_)));
        assert!(!dest.exists());

        let payload = b"verified-bytes";
        let ok_sha = Sha256::digest(payload).encode_hex::<String>();
        let ok_raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
            payload.len()
        );
        let mut raw_bytes = ok_raw.into_bytes();
        raw_bytes.extend_from_slice(payload);

        let oversized_agent = mock_agent(&raw_bytes);
        let size_err = download_with_agent(
            &oversized_agent,
            "https://mock.local/model.bin",
            &dest,
            &ok_sha,
            4,
        )
        .unwrap_err();
        assert!(matches!(size_err, PdfToCsvError::Security(_)));
        assert!(!dest.exists());

        let ok_agent = mock_agent(&raw_bytes);
        let saved = download_with_agent(
            &ok_agent,
            "https://mock.local/model.bin",
            &dest,
            &ok_sha,
            1024,
        )
        .unwrap();
        assert_eq!(saved, dest);
        assert_eq!(fs::read(&dest).unwrap(), payload);
    }

    #[test]
    fn retry_fs_op_retries_transient_permission_denied_and_handles_missing_remove() {
        let mut attempts = 0usize;
        let val = retry_fs_op_with_delays(&[0, 0, 0], || {
            attempts += 1;
            if attempts < 3 {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "transient antivirus lock",
                ))
            } else {
                Ok("ok")
            }
        })
        .expect("should recover on 3rd attempt");
        assert_eq!(val, "ok");
        assert_eq!(attempts, 3);

        // Non-retryable error (e.g. NotFound) fails immediately without retries.
        let mut nf_attempts = 0usize;
        let nf_err = retry_fs_op_with_delays(&[0, 0, 0], || {
            nf_attempts += 1;
            Err::<(), _>(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"))
        })
        .unwrap_err();
        assert_eq!(nf_err.kind(), std::io::ErrorKind::NotFound);
        assert_eq!(nf_attempts, 1);

        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("sample.bin");
        assert!(!remove_file_with_retry(&file).unwrap());
        fs::write(&file, b"abc").unwrap();
        assert!(remove_file_with_retry(&file).unwrap());
        assert!(!file.exists());

        // Persistent PermissionDenied exhausts delays + final attempt and surfaces the error.
        let mut perm_attempts = 0usize;
        let perm_err = retry_fs_op_with_delays(&[0, 0, 0], || {
            perm_attempts += 1;
            Err::<(), _>(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "persistent lock",
            ))
        })
        .unwrap_err();
        assert_eq!(perm_err.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(perm_attempts, 4);

        // lock_key_for_path normalizes `.` and `..` segments to the same lock key.
        let plain = tmp.path().join("model.onnx");
        let dotted = tmp.path().join(".").join("model.onnx");
        let parented = tmp.path().join("sub").join("..").join("model.onnx");
        assert_eq!(
            lock_key_for_path(&plain).unwrap(),
            lock_key_for_path(&dotted).unwrap()
        );
        assert_eq!(
            lock_key_for_path(&plain).unwrap(),
            lock_key_for_path(&parented).unwrap()
        );
        assert_eq!(
            lexical_normalize_path(Path::new("/a/b/../c/./d/")),
            PathBuf::from("/a/c/d")
        );
        assert_eq!(
            lexical_normalize_path(Path::new("/../../a")),
            PathBuf::from("/a")
        );

        // user_lock_dir must never resolve to the shared global /tmp/pdf-to-csv-locks path.
        let lock_dir = user_lock_dir(&plain);
        assert_ne!(lock_dir, std::env::temp_dir().join("pdf-to-csv-locks"));
        let _guard = acquire_path_lock(&plain).unwrap();

        // When primary lock dir is unwritable (e.g. regular file blocking directory creation in a
        // read-only container $HOME), fallback lock dir under dest's parent succeeds cleanly.
        let blocker = tmp.path().join("unwritable_cache");
        fs::write(&blocker, b"not-a-dir").unwrap();
        let fallback_dir = tmp.path().join(".pdf2csv-locks");
        let fb_file = open_lock_file_with_fallback(&blocker, Some(&fallback_dir), "testkey")
            .expect("fallback lock dir should succeed when primary is blocked");
        drop(fb_file);
        assert!(fallback_dir.join("testkey.lock").is_file());
    }
}
