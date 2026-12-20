//! Translation tables as the gene finder uses them (spec 02 §2.1-2.2): which codons are starts and
//! stops, and amino-acid translation for protein output. Codons are given as 2-bit codes
//! (A0 G1 C2 T3); an unknown letter is already a C here.

pub const ACCEPTED: &[u8] = &[1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25];

const A: u8 = 0;
const G: u8 = 1;
const C: u8 = 2;
const T: u8 = 3;

fn atg_only(t: u8) -> bool {
    matches!(t, 6 | 10 | 14 | 15 | 16 | 22)
}

/// Start type of a codon (0 ATG, 1 GTG, 2 TTG) if the table allows it as a start.
pub fn start_type(t: u8, c: [u8; 3]) -> Option<u8> {
    if c[1] != T || c[2] != G {
        return None;
    }
    match c[0] {
        A => Some(0),
        G if !atg_only(t) && !matches!(t, 1 | 3 | 12 | 22) => Some(1),
        T if !atg_only(t) && !matches!(t, 1 | 2 | 3 | 9 | 21 | 22 | 23 | 24) => Some(2),
        _ => None,
    }
}

/// Two tables that agree on every start and stop codon give the same ORFs, nodes and gene scores.
pub fn same_genes(a: u8, b: u8) -> bool {
    (0..64u8).all(|i| {
        let c = [i >> 4, (i >> 2) & 3, i & 3];
        is_stop(a, c) == is_stop(b, c) && start_type(a, c) == start_type(b, c)
    })
}

pub fn is_stop(t: u8, c: [u8; 3]) -> bool {
    match c {
        [T, A, G] => !matches!(t, 6 | 15 | 16 | 22),
        [T, G, A] => !matches!(t, 2 | 3 | 4 | 5 | 9 | 10 | 13 | 14 | 21 | 25),
        [T, A, A] => !matches!(t, 6 | 14),
        [A, G, A] | [A, G, G] => t == 2,
        [T, C, A] => t == 22,
        [T, T, A] => t == 23,
        _ => false,
    }
}

/// Amino acid of a codon (spec 02 §2.2). `first_of_nonedge_gene`: first codon of a gene whose start
/// node is not an edge start.
pub fn translate(t: u8, c: [u8; 3], first_of_nonedge_gene: bool) -> u8 {
    if is_stop(t, c) {
        return b'*';
    }
    if first_of_nonedge_gene && start_type(t, c).is_some() {
        return b'M';
    }
    match c {
        [T, A, A] => match t {
            6 => b'Q',
            14 => b'Y',
            _ => b'X',
        },
        [T, A, G] => match t {
            6 | 15 => b'Q',
            22 => b'L',
            _ => b'X',
        },
        [T, G, A] => if t == 25 { b'G' } else { b'W' },
        [C, T, T] | [C, T, C] | [C, T, A] => if t == 3 { b'T' } else { b'L' },
        [C, T, G] => match t {
            3 => b'T',
            12 => b'S',
            _ => b'L',
        },
        [A, T, A] => if matches!(t, 2 | 3 | 5 | 13 | 21) { b'M' } else { b'I' },
        [A, A, A] => if matches!(t, 9 | 14 | 21) { b'N' } else { b'K' },
        [A, G, A] | [A, G, G] => match t {
            13 => b'G',
            5 | 9 | 14 | 21 => b'S',
            _ => b'R',
        },
        [T, T, T] | [T, T, C] => b'F',
        [T, T, A] | [T, T, G] => b'L',
        [T, C, _] => b'S',
        [T, A, T] | [T, A, C] => b'Y',
        [T, G, T] | [T, G, C] => b'C',
        [T, G, G] => b'W',
        [C, C, _] => b'P',
        [C, A, T] | [C, A, C] => b'H',
        [C, A, A] | [C, A, G] => b'Q',
        [C, G, _] => b'R',
        [A, T, T] | [A, T, C] => b'I',
        [A, T, G] => b'M',
        [A, C, _] => b'T',
        [A, A, T] | [A, A, C] => b'N',
        [A, A, G] => b'K',
        [A, G, T] | [A, G, C] => b'S',
        [G, T, _] => b'V',
        [G, C, _] => b'A',
        [G, A, T] | [G, A, C] => b'D',
        [G, A, A] | [G, A, G] => b'E',
        [G, G, _] => b'G',
        _ => b'X',
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(s: &[u8; 3]) -> [u8; 3] {
        let f = |c: u8| match c { b'A' => 0, b'G' => 1, b'C' => 2, _ => 3 };
        [f(s[0]), f(s[1]), f(s[2])]
    }

    #[test]
    fn table_sets_match_spec() {
        let stops = |t| {
            let mut v = Vec::new();
            for a in 0..4 { for b in 0..4 { for c in 0..4 { if is_stop(t, [a, b, c]) { v.push([a, b, c]); } } } }
            v.len()
        };
        assert_eq!(stops(11), 3);
        assert_eq!(stops(4), 2);
        assert_eq!(stops(2), 4);
        assert_eq!(stops(23), 4);
        assert_eq!(start_type(11, enc(b"TTG")), Some(2));
        assert_eq!(start_type(1, enc(b"GTG")), None);
        assert_eq!(start_type(12, enc(b"TTG")), Some(2));
        assert_eq!(translate(16, enc(b"TAG"), false), b'X');
        assert_eq!(translate(4, enc(b"TGA"), false), b'W');
        assert_eq!(translate(11, enc(b"GTG"), true), b'M');
        assert_eq!(translate(11, enc(b"GTG"), false), b'V');
    }
}
