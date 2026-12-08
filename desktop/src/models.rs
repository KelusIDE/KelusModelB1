//! The models this app can run, where they are stored, and their download from kani.kelus.org (the same files the
//! website uses, checked against the SHA-256 in their manifest before use).
use crate::engine::Model;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const SITE: &str = "https://kani.kelus.org/models";

pub struct Entry {
    pub id: &'static str,
    pub name: &'static str,
    pub blurb: &'static str,
    pub bytes: u64,
    pub max_tokens: usize,
}

pub const CATALOG: &[Entry] = &[
    Entry {
        id: "otter-4-13",
        name: "Kani Otter 4.13",
        blurb: "Chat and everyday questions. 306M parameters, 1,024-token memory.",
        bytes: 307_486_720,
        max_tokens: 768,
    },
    Entry {
        id: "cide-5-1",
        name: "Cide 5.1",
        blurb: "Coding: websites, Python, React and 19 languages. 306M parameters, 4,096-token memory.",
        bytes: 307_486_720,
        max_tokens: 3072,
    },
];

pub fn entry(id: &str) -> &'static Entry {
    CATALOG.iter().find(|e| e.id == id).unwrap_or(&CATALOG[0])
}

/// Where downloaded models live: KANI_MODEL_DIR if set (a folder like the site's models/, for development),
/// else the app's data folder (Application Support on macOS, %APPDATA% on Windows).
pub fn models_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("KANI_MODEL_DIR") {
        return PathBuf::from(dir);
    }
    directories::ProjectDirs::from("org", "Kelus", "Kani")
        .map(|d| d.data_dir().join("models"))
        .unwrap_or_else(|| PathBuf::from("models"))
}

pub fn folder(id: &str) -> PathBuf {
    models_dir().join(id)
}

pub fn is_downloaded(id: &str) -> bool {
    let dir = folder(id);
    dir.join("b1.json").is_file() && dir.join("b1.bin").is_file()
}

pub fn load(id: &str) -> Result<Model, String> {
    let dir = folder(id);
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("b1.json"))
            .map_err(|e| format!("Could not read the model: {e}"))?,
    )
    .map_err(|e| format!("The model description is damaged: {e}"))?;
    let weights = std::fs::read(dir.join("b1.bin"))
        .map_err(|e| format!("Could not read the model weights: {e}"))?;
    if let Some(bytes) = manifest["bytes"].as_u64() {
        if weights.len() as u64 != bytes {
            return Err(
                "The model weights are incomplete. Delete the model and download it again.".into(),
            );
        }
    }
    Model::load(manifest, &weights)
}

/// Progress of a download, shared with the window.
#[derive(Default)]
pub struct Progress {
    pub done: AtomicU64,
    pub total: AtomicU64,
    pub cancel: AtomicBool,
}

pub(crate) fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .user_agent(concat!("Kani-Desktop/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Some(std::time::Duration::from_secs(20)))
        .build()
        .into()
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Download one model's manifest and weights, verify them, then move them into place.
pub fn download(id: &str, progress: Arc<Progress>) -> Result<(), String> {
    let agent = agent();
    let dir = folder(id);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    let manifest_text = agent
        .get(&format!("{SITE}/{id}/b1.json"))
        .call()
        .map_err(|e| format!("Could not reach kani.kelus.org: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("The model description did not download: {e}"))?;
    let manifest: serde_json::Value = serde_json::from_str(&manifest_text)
        .map_err(|e| format!("The model description is damaged: {e}"))?;
    let sha = manifest["weights_sha256"]
        .as_str()
        .ok_or("The model has no checksum")?
        .to_owned();
    let bytes = manifest["bytes"].as_u64().ok_or("The model has no size")?;
    progress.total.store(bytes, Ordering::Relaxed);
    let part = dir.join("b1.bin.part");
    let mut response = agent
        .get(&format!("{SITE}/{id}/b1.bin"))
        .call()
        .map_err(|e| format!("Could not download the model: {e}"))?;
    let mut reader = response.body_mut().with_config().limit(bytes + 1).reader();
    let mut file = std::fs::File::create(&part)
        .map_err(|e| format!("Could not write {}: {e}", part.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        if progress.cancel.load(Ordering::Relaxed) {
            drop(file);
            let _ = std::fs::remove_file(&part);
            return Err("Download canceled.".into());
        }
        let n = reader
            .read(&mut buffer)
            .map_err(|e| format!("The download stopped: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
        file.write_all(&buffer[..n])
            .map_err(|e| format!("Could not save the model (is the disk full?): {e}"))?;
        done += n as u64;
        progress.done.store(done, Ordering::Relaxed);
    }
    file.flush().map_err(|e| e.to_string())?;
    drop(file);
    if done != bytes || hex(&hasher.finalize()) != sha {
        let _ = std::fs::remove_file(&part);
        return Err("The download failed verification. Try again.".into());
    }
    std::fs::rename(&part, dir.join("b1.bin")).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("b1.json"), manifest_text).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn delete(id: &str) -> std::io::Result<()> {
    if std::env::var_os("KANI_MODEL_DIR").is_some() {
        return Err(std::io::Error::other(
            "Models in KANI_MODEL_DIR are not deleted by the app.",
        ));
    }
    let dir = folder(id);
    for name in ["b1.bin", "b1.json", "b1.bin.part"] {
        let path: &Path = &dir.join(name);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
    }
    let _ = std::fs::remove_dir(&dir);
    Ok(())
}

#[cfg(test)]
mod tests {
    /// Downloads Kani Otter 4.13 for real (307 MB) into a temporary folder: `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn real_download() {
        let dir = std::env::temp_dir().join(format!("kani-download-{}", std::process::id()));
        unsafe { std::env::set_var("KANI_MODEL_DIR", &dir) };
        let progress = std::sync::Arc::new(super::Progress::default());
        super::download("otter-4-13", progress.clone()).unwrap();
        assert!(super::is_downloaded("otter-4-13"));
        assert!(super::load("otter-4-13").is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
