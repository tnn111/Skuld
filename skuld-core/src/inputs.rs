//! Input files, read once per process. The leaderless-gate restart (main.rs) runs the pipeline again, and a pipe or a
//! process substitution cannot be read twice (read again, piped input would fail and piped evidence would be silently
//! lost). `-` is standard input.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

fn cache() -> &'static Mutex<HashMap<PathBuf, Arc<Vec<u8>>>> {
    static C: OnceLock<Mutex<HashMap<PathBuf, Arc<Vec<u8>>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The bytes of `path` (`-`: standard input), read on first use and kept for the rest of the process; a gzip file is
/// decompressed.
pub fn bytes(path: &Path) -> std::io::Result<Arc<Vec<u8>>> {
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(b) = c.get(path) {
        return Ok(Arc::clone(b));
    }
    let mut data = Vec::new();
    if path.as_os_str() == "-" {
        std::io::stdin().lock().read_to_end(&mut data)?;
    } else {
        std::fs::File::open(path)?.read_to_end(&mut data)?;
    }
    // gzip (also several members one after another, as bgzip writes them) is read through
    if data.starts_with(&[0x1f, 0x8b]) {
        let mut plain = Vec::new();
        flate2::read::MultiGzDecoder::new(&data[..]).read_to_end(&mut plain).map_err(|e| std::io::Error::new(e.kind(), format!("gzip: {e}")))?;
        data = plain;
    }
    let b = Arc::new(data);
    c.insert(path.to_path_buf(), Arc::clone(&b));
    Ok(b)
}

/// The text of `path` (UTF-8, as `std::fs::read_to_string`), read on first use and kept.
pub fn text(path: &Path) -> std::io::Result<String> {
    let b = bytes(path)?;
    String::from_utf8(b.as_ref().clone()).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_once() {
        let dir = std::env::temp_dir().join(format!("skuld_inputs_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.txt");
        std::fs::write(&p, "first").unwrap();
        assert_eq!(text(&p).unwrap(), "first");
        // a second read returns the first contents (a pipe could not be read again)
        std::fs::write(&p, "second").unwrap();
        assert_eq!(text(&p).unwrap(), "first");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
