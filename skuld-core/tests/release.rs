//! skuld-core's tests on a small public genome, TM7x (Nanosynbacter lyticus TM7x, NZ_CP007496.1; ../tests/data), run by
//! `cargo test --release` on every change (Linux and macOS, .github/workflows/tests.yml).
//!
//! The calls are compared with expected files made by this program (../tests/data/expected). Linux and macOS builds give the
//! same genes, but the system's maths library can differ in a value's last bit, which can move a printed number by one in
//! its last digit; so numbers in the gene lines may differ by one unit of their last printed digit, and nothing else may
//! differ. To remake the expected files after a change that is meant to change the calls: SKULD_BLESS=1 cargo test --release.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_skuld-core");

fn data(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data").join(name).to_string_lossy().into_owned()
}

fn genome() -> String {
    data("tm7x.fna.gz")
}

/// A folder of its own for each test's files, removed when the test passes.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Scratch {
        let d = std::env::temp_dir().join(format!("skuld-core-test-{}-{test}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Scratch(d)
    }

    fn file(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn run(args: &[&str]) -> Output {
    Command::new(BIN).args(args).output().unwrap()
}

fn run_ok(args: &[&str]) {
    let o = run(args);
    assert!(o.status.success(), "skuld-core {} failed: {}", args.join(" "), String::from_utf8_lossy(&o.stderr));
}

/// A run that must stop with this exit code and an error message.
fn run_refused(args: &[&str], code: i32) -> String {
    let o = run(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(o.status.code(), Some(code), "skuld-core {}: exit {:?}, expected {code}; {err}", args.join(" "), o.status.code());
    assert!(err.contains("Error:"), "skuld-core {}: no error message: {err}", args.join(" "));
    err
}

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn read_gz(path: &str) -> String {
    let mut s = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"))).read_to_string(&mut s).unwrap();
    s
}

/// The text without the build stamp " (git ...)" of the header line.
fn unstamped(t: &str) -> String {
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(i) = rest.find(" (git ") {
        let Some(j) = rest[i..].find(')') else { break };
        out.push_str(&rest[..i]);
        rest = &rest[i + j + 1..];
    }
    out.push_str(rest);
    out
}

/// Two printed numbers that are equal, or differ by one unit of their last digit (both written with a decimal point and the
/// same number of digits after it; whole numbers, such as partial=01, must be equal).
fn close(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let (Ok(x), Ok(y)) = (a.parse::<f64>(), b.parse::<f64>()) else { return false };
    let decimals = |s: &str| s.find('.').map_or(0, |i| s.len() - i - 1);
    let d = decimals(a);
    d > 0 && d == decimals(b) && !a.contains(['e', 'E']) && !b.contains(['e', 'E']) && (x - y).abs() <= 1.000001 * 10f64.powi(-(d as i32))
}

/// The same lines, the build stamp aside; in a gene line, numbers may differ by one unit of their last printed digit.
fn assert_same_calls(got: &str, want: &str, what: &str) {
    let (g, w) = (unstamped(got), unstamped(want));
    let (gl, wl): (Vec<&str>, Vec<&str>) = (g.lines().collect(), w.lines().collect());
    assert_eq!(gl.len(), wl.len(), "{what}: {} lines, expected {}", gl.len(), wl.len());
    for (k, (a, b)) in gl.iter().zip(&wl).enumerate() {
        if a == b {
            continue;
        }
        let (ca, cb): (Vec<&str>, Vec<&str>) = (a.split('\t').collect(), b.split('\t').collect());
        let ok = !a.starts_with('#')
            && ca.len() == 9
            && cb.len() == 9
            && (0..8).all(|i| ca[i] == cb[i] || (i == 5 && close(ca[i], cb[i])))
            && {
                let (fa, fb): (Vec<&str>, Vec<&str>) = (ca[8].split(';').collect(), cb[8].split(';').collect());
                fa.len() == fb.len()
                    && fa.iter().zip(&fb).all(|(x, y)| {
                        x == y || matches!((x.split_once('='), y.split_once('=')), (Some((kx, vx)), Some((ky, vy))) if kx == ky && close(vx, vy))
                    })
            };
        assert!(ok, "{what}, line {}:\n  got      {a}\n  expected {b}", k + 1);
    }
}

fn blessing() -> bool {
    std::env::var_os("SKULD_BLESS").is_some()
}

/// The GFF at `path` against the expected file `name`; with SKULD_BLESS set, written as the expected file (one test makes
/// each expected file; the others compare with it, and are skipped while blessing).
fn check_gff(path: &str, name: &str) {
    let got = read(path);
    let want_path = data(&format!("expected/{name}"));
    if blessing() {
        std::fs::write(&want_path, unstamped(&got)).unwrap();
        return;
    }
    assert_same_calls(&got, &read(&want_path), name);
}

/// The GFF at `path` against the expected file `name`, which another test makes (nothing while blessing).
fn compare_gff(path: &str, name: &str) {
    if !blessing() {
        assert_same_calls(&read(path), &read(&data(&format!("expected/{name}"))), name);
    }
}

/// A FASTA output (proteins, genes' DNA) against the expected file `name` (gzip), byte for byte.
fn check_fasta_gz(path: &str, name: &str) {
    let got = read(path);
    let want_path = data(&format!("expected/{name}"));
    if blessing() {
        let mut e = flate2::write::GzEncoder::new(std::fs::File::create(&want_path).unwrap(), flate2::Compression::best());
        e.write_all(got.as_bytes()).unwrap();
        e.finish().unwrap();
        return;
    }
    let want = read_gz(&want_path);
    if got != want {
        let k = got.lines().zip(want.lines()).position(|(a, b)| a != b).unwrap_or(got.lines().count().min(want.lines().count()));
        panic!("{name}: differs from line {}:\n  got      {:?}\n  expected {:?}", k + 1, got.lines().nth(k), want.lines().nth(k));
    }
}

/// The gene lines of a GFF (its comment lines left out).
fn gene_lines(t: &str) -> String {
    t.lines().filter(|l| !l.starts_with('#')).map(|l| format!("{l}\n")).collect()
}

/// Skuld's default: the gene model with pLM-109Mf's evidence, made as the skuld command makes it (training, then the call
/// with the evidence of the candidate ORFs). The evidence file was made from pLM-109Mf's stored scores of these ORFs
/// (tm7x.pLM-109Mf.scores.tsv) and its calibration; the calls are those of Skuld's default.
#[test]
fn default_with_the_language_models_evidence() {
    let s = Scratch::new("default");
    let (trn, gff, faa, fna) = (s.file("tm7x.trn"), s.file("tm7x.gff"), s.file("tm7x.faa"), s.file("tm7x.fna"));
    run_ok(&["-i", &genome(), "-q", "-t", &trn]);
    run_ok(&[
        "-i", &genome(), "-q", "-t", &trn, "--orf-evidence", &data("tm7x.evidence.tsv"), "--orf-evidence-weight", "0.3", "-o", &gff, "-a", &faa, "-d", &fna,
    ]);
    check_gff(&gff, "tm7x.default.gff");
    check_fasta_gz(&faa, "tm7x.default.faa.gz");
    check_fasta_gz(&fna, "tm7x.default.fna.gz");
}

/// The gene model alone (the skuld command's --pLM none), in one step: the same calls with 1 thread, 4 and all cores.
#[test]
fn gene_model_alone_with_any_number_of_threads() {
    let s = Scratch::new("threads");
    for threads in ["1", "4", "0"] {
        let gff = s.file(&format!("tm7x.{threads}.gff"));
        run_ok(&["-i", &genome(), "-q", "--threads", threads, "-o", &gff]);
        if threads == "1" {
            check_gff(&gff, "tm7x.pLM_none.gff");
        } else {
            compare_gff(&gff, "tm7x.pLM_none.gff");
        }
    }
}

/// The files in a test's folder.
fn files_in(s: &Scratch) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(&s.0).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

/// A training file: -t trains and writes it (one file), then -t calls from it, with the same calls as in one step.
#[test]
fn training_file_round_trip() {
    let s = Scratch::new("training");
    let (trn, gff) = (s.file("tm7x.trn"), s.file("tm7x.gff"));
    run_ok(&["-i", &genome(), "-q", "-t", &trn]);
    assert_eq!(files_in(&s), ["tm7x.trn"], "training writes one file");
    assert!(std::fs::read(&trn).unwrap().starts_with(b"skuld-training 1\n"), "not a training file of Skuld's model");
    run_ok(&["-i", &genome(), "-q", "-t", &trn, "-o", &gff]);
    compare_gff(&gff, "tm7x.pLM_none.gff");
}

/// A training file that does not fit: one cut short, and one of Prodigal's model given to Skuld's, are refused (exit 4).
#[test]
fn training_files_refused() {
    let s = Scratch::new("training_refused");
    let (trn, ptrn, cut) = (s.file("tm7x.trn"), s.file("prodigal.trn"), s.file("cut.trn"));
    run_ok(&["-i", &genome(), "-q", "-t", &trn]);
    let data = std::fs::read(&trn).unwrap();
    std::fs::write(&cut, &data[..data.len() / 2]).unwrap();
    let err = run_refused(&["-i", &genome(), "-q", "-t", &cut, "-o", &s.file("x.gff")], 4);
    assert!(err.contains("not a valid training file"), "{err}");
    run_ok(&["-i", &genome(), "-q", "--model", "prodigal", "-t", &ptrn]);
    assert!(!std::fs::read(&ptrn).unwrap().starts_with(b"skuld-training"), "--model prodigal wrote Skuld's format, not Prodigal's");
    run_refused(&["-i", &genome(), "-q", "-t", &ptrn, "-o", &s.file("y.gff")], 4);
    // one byte changed in its parameters: refused by the checksum
    let changed = s.file("changed.trn");
    let mut c = data.clone();
    let params = c.windows(12).position(|w| w == b"part\tparams\t").unwrap() + 40;
    c[params] ^= 0x01;
    std::fs::write(&changed, &c).unwrap();
    let err = run_refused(&["-i", &genome(), "-q", "-t", &changed, "-o", &s.file("w.gff")], 4);
    assert!(err.contains("checksum does not match"), "{err}");
    // a file without its context part: refused by the checksum, and with a checksum made for it, as incomplete
    let body = &data[..data[..data.len() - 1].iter().rposition(|&b| b == b'\n').unwrap() + 1];
    let part = body.windows(13).position(|w| w == b"part\tcontext\t").unwrap();
    let nl = part + body[part..].iter().position(|&b| b == b'\n').unwrap();
    let len: usize = std::str::from_utf8(&body[part + 13..nl]).unwrap().parse().unwrap();
    let without = [&body[..part], &body[nl + 1 + len + 1..]].concat();
    let damaged = s.file("damaged.trn");
    std::fs::write(&damaged, [without.as_slice(), &data[body.len()..]].concat()).unwrap();
    let err = run_refused(&["-i", &genome(), "-q", "-t", &damaged, "-o", &s.file("z.gff")], 4);
    assert!(err.contains("checksum does not match"), "{err}");
    std::fs::write(&damaged, [without.as_slice(), format!("end\tcrc32\t{:08x}\n", crc32fast::hash(&without)).as_bytes()].concat()).unwrap();
    let err = run_refused(&["-i", &genome(), "-q", "-t", &damaged, "-o", &s.file("z.gff")], 4);
    assert!(err.contains("context model is missing"), "{err}");
}

/// Outputs: a directory is refused at once; a link to a file keeps the link, and a run that fails leaves the file it
/// names as it was.
#[test]
fn outputs_directory_and_link() {
    let s = Scratch::new("outputs");
    let dir = s.file("results");
    std::fs::create_dir(&dir).unwrap();
    run_refused(&["-i", &genome(), "-q", "-o", &dir], 7);
    #[cfg(unix)]
    {
        let (earlier, link, tiny) = (s.file("earlier.gff"), s.file("link.gff"), s.file("tiny.fna"));
        std::fs::write(&earlier, "earlier results\n").unwrap();
        std::os::unix::fs::symlink(&earlier, &link).unwrap();
        // too small to train on: the run fails, the earlier file stays
        std::fs::write(&tiny, &read_gz(&genome())[..12_000]).unwrap();
        run_refused(&["-i", &tiny, "-q", "-o", &link], 10);
        assert_eq!(read(&earlier), "earlier results\n");
        // a run that succeeds writes the file the link names, and the link stays
        run_ok(&["-i", &genome(), "-q", "-o", &link]);
        assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        compare_gff(&earlier, "tm7x.pLM_none.gff");
    }
}

/// Inputs that leave training nothing to count (unknown bases, a simple repeat) stop with a clear message (exit 10).
#[test]
fn degenerate_inputs_refused() {
    let s = Scratch::new("degenerate");
    for (name, seq) in [("ns.fna", "N".repeat(30_000) + &"ACGT".repeat(10)), ("repeat.fna", "AT".repeat(15_000))] {
        let f = s.file(name);
        let lines: Vec<&str> = seq.as_bytes().chunks(80).map(|c| std::str::from_utf8(c).unwrap()).collect();
        std::fs::write(&f, format!(">x\n{}\n", lines.join("\n"))).unwrap();
        let err = run_refused(&["-i", &f, "-q", "-o", &s.file("x.gff")], 10);
        assert!(err.contains("-t"), "{err}");
    }
}

/// ORF evidence without rows is refused: the calls would otherwise go without it, silently.
#[test]
fn orf_evidence_without_rows_refused() {
    let s = Scratch::new("empty_evidence");
    let ev = s.file("empty.tsv");
    std::fs::write(&ev, "seqid\tstrand\tstop\tscore\n").unwrap();
    run_refused(&["-i", &genome(), "-q", "--orf-evidence", &ev, "-o", &s.file("x.gff")], 5);
}

/// Prodigal's model (--model prodigal), in one step and through a training file.
#[test]
fn prodigal_model() {
    let s = Scratch::new("prodigal");
    let (gff, trn, gff2) = (s.file("tm7x.gff"), s.file("tm7x.trn"), s.file("tm7x.2.gff"));
    run_ok(&["-i", &genome(), "-q", "--model", "prodigal", "-o", &gff]);
    check_gff(&gff, "tm7x.model_prodigal.gff");
    run_ok(&["-i", &genome(), "-q", "--model", "prodigal", "-t", &trn]);
    run_ok(&["-i", &genome(), "-q", "--model", "prodigal", "-t", &trn, "-o", &gff2]);
    compare_gff(&gff2, "tm7x.model_prodigal.gff");
}

/// Profiles of one's own (--profiles) in place of the built-in set: here one family, Pfam's Ribosomal_L36.
#[test]
fn profiles_of_ones_own() {
    let s = Scratch::new("profiles");
    let gff = s.file("tm7x.gff");
    run_ok(&["-i", &genome(), "-q", "--profiles", &data("Ribosomal_L36.hmm"), "-o", &gff]);
    // the built-in set (46 families with hits in TM7x) is replaced: only the one family names a call
    let named: Vec<String> = gene_lines(&read(&gff)).lines().filter_map(|l| l.split("homology=").nth(1)).map(|h| h.split(';').next().unwrap().to_string()).collect();
    assert_eq!(named, ["Ribosomal_L36"], "the calls named by profiles");
    check_gff(&gff, "tm7x.profiles_L36.gff");
}

/// --profiles none: no profile evidence (the same calls as the profiles' evidence set to zero); no call names a profile.
#[test]
fn profiles_none() {
    let s = Scratch::new("profiles_none");
    let gff = s.file("tm7x.gff");
    run_ok(&["-i", &genome(), "-q", "--profiles", "none", "-o", &gff]);
    assert!(!gene_lines(&read(&gff)).contains("homology="), "a call names a profile");
    check_gff(&gff, "tm7x.profiles_none.gff");
}

/// A profile without its gathering thresholds (GA line) is refused.
#[test]
fn profiles_need_ga_lines() {
    let s = Scratch::new("profiles_ga");
    let hmm = s.file("no_ga.hmm");
    let text: String = read(&data("Ribosomal_L36.hmm")).lines().filter(|l| !l.starts_with("GA ")).map(|l| format!("{l}\n")).collect();
    std::fs::write(&hmm, text).unwrap();
    let err = run_refused(&["-i", &genome(), "-q", "--profiles", &hmm, "-o", &s.file("x.gff")], 5);
    assert!(err.contains("GA"), "the message does not name the GA line: {err}");
}

/// -g auto chooses code 11 for TM7x: the same genes as with the default -g 11.
#[test]
fn genetic_code_auto() {
    let s = Scratch::new("auto");
    let gff = s.file("tm7x.gff");
    run_ok(&["-i", &genome(), "-q", "-g", "auto", "-o", &gff]);
    if !blessing() {
        assert_same_calls(&gene_lines(&read(&gff)), &gene_lines(&read(&data("expected/tm7x.pLM_none.gff"))), "-g auto");
    }
}

/// Partial genes (running off a sequence end) are written and marked (partial=10, 01 or 11); -c leaves them out.
#[test]
fn closed_ends() {
    let s = Scratch::new("closed");
    let (open, closed) = (s.file("open.gff"), s.file("closed.gff"));
    run_ok(&["-i", &genome(), "-q", "-o", &open]);
    run_ok(&["-i", &genome(), "-q", "-c", "-o", &closed]);
    let partial = |t: &str| t.lines().filter(|l| !l.starts_with('#') && !l.contains(";partial=00;")).count();
    assert!(partial(&read(&open)) > 0, "TM7x has a gene running off its sequence end; none is marked");
    assert_eq!(partial(&read(&closed)), 0, "-c wrote partial genes");
}

/// A gzip file and the plain file give the same calls.
#[test]
fn gzip_and_plain_input() {
    let s = Scratch::new("gzip");
    let (plain, gff) = (s.file("tm7x.fna"), s.file("tm7x.gff"));
    std::fs::write(&plain, read_gz(&genome())).unwrap();
    run_ok(&["-i", &plain, "-q", "-o", &gff]);
    compare_gff(&gff, "tm7x.pLM_none.gff");
}

/// Inputs that are refused before anything is read: not DNA, not FASTA, compressed other than with gzip, duplicate record
/// names.
#[test]
fn inputs_refused() {
    let s = Scratch::new("inputs");
    let dna = read_gz(&genome());
    let cases: [(&str, Vec<u8>); 4] = [
        ("protein.fa", b">p1\nMKVLAAGIVGLSLSAQAQEWTRDGHPKLLYIFEMKVLAAGIVGLSLSAQAQEWTRDGHPKLLYIFE\n".to_vec()),
        ("genbank.gb", b"LOCUS       X 600 bp DNA\nORIGIN\n        1 acgt\n//\n".to_vec()),
        ("bzip2.fna.bz2", b"BZh91AY&SY\x00\x00".to_vec()),
        ("duplicate.fna", format!("{dna}{dna}").into_bytes()),
    ];
    for (name, bytes) in cases {
        let f = s.file(name);
        std::fs::write(&f, bytes).unwrap();
        run_refused(&["-i", &f, "-q", "-o", &s.file("x.gff")], 5);
    }
}

/// FASTA headers that are refused, each with its message: a character that is not ASCII (Latin-1, and a UTF-8 non-breaking
/// space), a control character, a space right after '>', and a bare '>'.
#[test]
fn headers_refused() {
    let s = Scratch::new("headers");
    let dna = read_gz(&genome());
    let seq = dna.split_once('\n').unwrap().1;
    let cases: [(&str, Vec<u8>, &str); 5] = [
        ("latin1.fna", [b">tm7x strain M\xfcller\n".as_slice(), seq.as_bytes()].concat(), "not ASCII (byte 0xFC)"),
        ("utf8.fna", [">tm7x\u{a0}x\n".as_bytes(), seq.as_bytes()].concat(), "not ASCII (byte 0xC2)"),
        ("control.fna", [b">tm7x\x0bx\n".as_slice(), seq.as_bytes()].concat(), "a control character (byte 0x0B)"),
        ("space.fna", format!("> tm7x\n{seq}").into_bytes(), "no name right after '>'"),
        ("bare.fna", format!(">\n{seq}").into_bytes(), "no name right after '>'"),
    ];
    for (name, bytes, msg) in cases {
        let f = s.file(name);
        std::fs::write(&f, bytes).unwrap();
        let err = run_refused(&["-i", &f, "-q", "-o", &s.file("x.gff")], 5);
        assert!(err.contains(msg), "{name}: {err}");
    }
}

/// Options that are refused: a genetic code other than 11, 4, 25 or auto; -n with Skuld's model; metagenome mode.
#[test]
fn options_refused() {
    let s = Scratch::new("options");
    let out = s.file("x.gff");
    run_refused(&["-i", &genome(), "-q", "-g", "5", "-o", &out], 15);
    run_refused(&["-i", &genome(), "-q", "-n", "-o", &out], 15);
    run_refused(&["-i", &genome(), "-q", "--meta-library", &s.file("lib"), "-o", &out], 15);
    run_refused(&["-i", &genome(), "-q", "--evidence", &data("tm7x.evidence.tsv"), "-o", &out], 15);
}

/// The diagnostic tables (--features, --posteriors) are left out of the help but still written; the options that are not
/// part of this version are left out of it too.
#[test]
fn hidden_options() {
    let help = String::from_utf8(run(&["--help"]).stdout).unwrap();
    for opt in ["--features", "--posteriors", "--evidence", "--meta-library"] {
        assert!(!help.contains(opt), "--help shows {opt}");
    }
    let s = Scratch::new("hidden");
    let (features, posteriors) = (s.file("tm7x.features"), s.file("tm7x.posteriors"));
    run_ok(&["-i", &genome(), "-q", "--features", &features, "--posteriors", &posteriors, "-o", &s.file("tm7x.gff")]);
    for f in [&features, &posteriors] {
        assert!(read(f).lines().count() > 712, "{f} holds too little");
    }
}
