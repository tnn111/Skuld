//! The build stamp in `skuld-core --version` and in every output's header: the git commit of the source tree when the
//! program is built from a git checkout ("-dirty" marks uncommitted changes in this crate), nothing otherwise (a release
//! archive). SKULD_GIT, when set, gives the commit instead (an empty value: none).

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    println!("cargo:rerun-if-env-changed=SKULD_GIT");
    let commit = match std::env::var("SKULD_GIT") {
        Ok(given) => given,
        Err(_) => {
            for p in ["../.git/HEAD", "../.git/index", "src"] {
                println!("cargo:rerun-if-changed={p}");
            }
            match git(&["rev-parse", "--short=10", "HEAD"]) {
                Some(hash) => {
                    let dirty = git(&["status", "--porcelain", "--", "."]).is_some_and(|s| !s.is_empty());
                    format!("{hash}{}", if dirty { "-dirty" } else { "" })
                }
                None => String::new(),
            }
        }
    };
    let stamp = if commit.is_empty() { String::new() } else { format!(" (git {commit})") };
    println!("cargo:rustc-env=SKULD_BUILD={stamp}");
}
