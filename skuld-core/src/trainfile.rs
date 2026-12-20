//! The training file (-t) of Skuld's model: one file with everything a call from it needs to reproduce a single run.
//!
//! It starts with a text header: the line "skuld-training 1", then "key\tvalue" lines (the version, the model, the RBS
//! model, the genetic code, the options that shaped training, the existence statistic's settings and offsets). Its parts
//! follow, each as a line "part\t<name>\t<length in bytes>", the part's bytes and a newline: "params" (Prodigal's
//! parameters, in the binary layout of Prodigal's own training file), and as text "context" (the start-context model),
//! "mechanism" (the initiation-mechanism model) and "imm" (the coding chains of the existence statistic); and, added by
//! the skuld command, "reference" (the training genome's amino-acid make-up and GC, for the language model's evidence;
//! skuld-core keeps it and does not use it). The last line,
//! "end\tcrc32\t" and the CRC-32 of every byte before it (8 hexadecimal digits), closes the file: a file cut short,
//! damaged or changed is refused before anything in it is used.
//!
//! With --model prodigal the training file is Prodigal's own: the parameters alone, as Prodigal writes them.

use std::collections::HashMap;

/// The first line of a training file of Skuld's model (a Prodigal training file, binary, does not start with it).
pub const MAGIC: &str = "skuld-training 1\n";

/// The parts a training file may hold, in the order they are written ("reference" by the skuld command, after training).
pub const PARTS: [&str; 5] = ["params", "context", "mechanism", "imm", "reference"];

/// The start of the last line, which holds the checksum of everything before it.
const END: &str = "end\tcrc32\t";

/// The header (starting with MAGIC, one "key\tvalue" line per field) and the parts, as the file's bytes, closed by the end
/// line with their checksum.
pub fn encode(header: &str, parts: &[(&str, &[u8])]) -> Vec<u8> {
    debug_assert!(header.starts_with(MAGIC) && header.ends_with('\n'));
    let mut out = header.as_bytes().to_vec();
    for (name, bytes) in parts {
        debug_assert!(PARTS.contains(name));
        out.extend_from_slice(format!("part\t{name}\t{}\n", bytes.len()).as_bytes());
        out.extend_from_slice(bytes);
        out.push(b'\n');
    }
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(format!("{END}{crc:08x}\n").as_bytes());
    out
}

/// Where the body (everything before the end line) ends, once the end line's checksum is found to match it.
fn checked_body(data: &[u8]) -> Result<usize, String> {
    let cut = "it is cut short or damaged (its last line is not the end line with the checksum)";
    let last = data.strip_suffix(b"\n").ok_or(cut)?;
    let start = last.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    let hex = std::str::from_utf8(&last[start..]).ok().and_then(|l| l.strip_prefix(END)).ok_or(cut)?;
    let want = u32::from_str_radix(hex, 16).ok().filter(|_| hex.len() == 8).ok_or(cut)?;
    if crc32fast::hash(&data[..start]) != want {
        return Err("it was changed or damaged (its checksum does not match its contents)".into());
    }
    Ok(start)
}

/// A training file of Skuld's model, read back: its header text (MAGIC and the "key\tvalue" lines) and its parts.
pub struct Contents {
    pub header: String,
    pub parts: HashMap<String, Vec<u8>>,
}

impl Contents {
    /// The header's fields (the lines after MAGIC).
    pub fn fields(&self) -> HashMap<String, String> {
        self.header.lines().skip(1).filter_map(|l| l.split_once('\t').map(|(k, v)| (k.to_string(), v.to_string()))).collect()
    }
}

/// The end of the line that starts at `pos` (the index of its newline).
fn line_end(data: &[u8], pos: usize) -> Option<usize> {
    data[pos..].iter().position(|&b| b == b'\n').map(|i| pos + i)
}

/// Reads a training file of Skuld's model, its checksum first; the error says what is wrong with it.
pub fn decode(data: &[u8]) -> Result<Contents, String> {
    if !data.starts_with(MAGIC.as_bytes()) {
        return Err("not a training file of Skuld's model".into());
    }
    let data = &data[..checked_body(data)?];
    // the header: its lines up to the first part (or the end)
    let mut pos = 0;
    while pos < data.len() {
        let nl = line_end(data, pos).ok_or("it is cut short in its header")?;
        if data[pos..nl].starts_with(b"part\t") {
            break;
        }
        pos = nl + 1;
    }
    let header = std::str::from_utf8(&data[..pos]).map_err(|_| "its header is not text")?.to_string();
    let mut parts = HashMap::new();
    loop {
        if pos == data.len() {
            return Ok(Contents { header, parts });
        }
        let nl = line_end(data, pos).ok_or("it is cut short")?;
        let line = std::str::from_utf8(&data[pos..nl]).map_err(|_| "a part's line is not text")?;
        let (name, len) = match line.split('\t').collect::<Vec<_>>().as_slice() {
            ["part", name, len] => (name.to_string(), len.parse::<usize>().map_err(|_| format!("the length of its part {name}"))?),
            _ => return Err(format!("an unexpected line {line:?}")),
        };
        if !PARTS.contains(&name.as_str()) {
            return Err(format!("an unknown part {name}"));
        }
        let start = nl + 1;
        let end = start.checked_add(len).filter(|&e| e < data.len() && data[e] == b'\n').ok_or_else(|| format!("its part {name} is cut short"))?;
        if parts.insert(name.clone(), data[start..end].to_vec()).is_some() {
            return Err(format!("its part {name} is given twice"));
        }
        pos = end + 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let params: Vec<u8> = (0..=255u8).chain(*b"\npart\t").collect();
        encode("skuld-training 1\nmodel\tskuld\ntable\t11\n", &[("params", &params), ("context", b"ctx text\nline 2\n"), ("imm", b"")])
    }

    #[test]
    fn round_trip() {
        let c = decode(&sample()).unwrap();
        assert_eq!(c.header, "skuld-training 1\nmodel\tskuld\ntable\t11\n");
        assert_eq!(c.fields().get("table").map(String::as_str), Some("11"));
        assert_eq!(c.parts["params"].len(), 262);
        assert_eq!(c.parts["context"], b"ctx text\nline 2\n");
        assert_eq!(c.parts["imm"], b"");
        assert!(!c.parts.contains_key("mechanism"));
    }

    #[test]
    fn damaged_files_refused() {
        let d = sample();
        for cut in [d.len() - 1, d.len() - 5, 40, 20] {
            assert!(decode(&d[..cut]).is_err(), "cut at {cut} read");
        }
        let mut more = d.clone();
        more.extend_from_slice(b"x");
        assert!(decode(&more).is_err());
        assert!(decode(b"part\tparams\t0\n\nend\n").is_err());
        let twice = encode("skuld-training 1\n", &[("context", b"a"), ("context", b"b")]);
        assert!(decode(&twice).err().unwrap().contains("given twice"));
        let body = b"skuld-training 1\npart\tother\t1\na\n";
        let unknown = [body.as_slice(), format!("{END}{:08x}\n", crc32fast::hash(body)).as_bytes()].concat();
        assert!(decode(&unknown).err().unwrap().contains("unknown part"));
    }

    /// One byte changed anywhere before the end line, the header's and the parts' alike: refused by the checksum.
    #[test]
    fn changed_bytes_refused() {
        let d = sample();
        let body = d.len() - (END.len() + 9);
        for k in (0..body).step_by(7) {
            let mut c = d.clone();
            c[k] ^= 0x10;
            let err = decode(&c).err().unwrap();
            assert!(err.contains("checksum") || k < MAGIC.len(), "byte {k}: {err}");
        }
    }

    /// The skuld command's part "reference" is read with the others.
    #[test]
    fn reference_part_kept() {
        let d = encode("skuld-training 1\n", &[("params", b"p"), ("reference", b"{\"band\": 1}")]);
        assert_eq!(decode(&d).unwrap().parts["reference"], b"{\"band\": 1}");
    }

    /// A file closed by a bare "end" (no checksum) is refused.
    #[test]
    fn checksum_required() {
        let d = sample();
        let bare = [&d[..d.len() - (END.len() + 9)], b"end\n"].concat();
        assert!(decode(&bare).err().unwrap().contains("not the end line with the checksum"));
    }
}
