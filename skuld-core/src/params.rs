//! Trained parameters and the training-file layout (spec 03 intro, 06 §6.4).

use std::io::{self, Read, Write};

pub const FILE_SIZE: usize = 558_392;

#[derive(Debug, Clone)]
pub struct Params {
    pub gc: f64,
    pub table: u8,
    pub st_wt: f64,
    pub bias: [f64; 3],
    pub type_wt: [f64; 3],
    pub uses_sd: bool,
    pub rbs_wt: [f64; 28],
    pub ups_comp: [[f64; 4]; 32],
    /// [length index 0..4][spacer class 0..4][word index 0..4096]
    pub mot_wt: Vec<f64>,
    pub no_mot: f64,
    pub gene_dc: Vec<f64>,
    // Global constants Prodigal fixes in code, exposed for fitting. Not stored in the training
    // file; the defaults reproduce Prodigal exactly.
    /// weight of the upstream composition score, as a fraction of st_wt (Prodigal 0.4)
    pub ups_wt: f64,
    /// multiplier on the truncation penalty for internal starts (Prodigal 1.0)
    pub trunc_scale: f64,
    /// short-gene equilibrium length in bp (Prodigal 250)
    pub short_eq: f64,
    /// floor on the coding score of a long ORF (length factor > 3) as a fraction of its length factor (Prodigal 0.5;
    /// -inf: no floor)
    pub long_floor: f64,
    /// hexamers with an unknown letter add 0 to the coding score instead of counting the letter as C (Skuld's model and
    /// runs with the coding EM, which trains without them). Prodigal false; not stored in the training file
    pub neutral_unknown: bool,
}

impl Params {
    pub fn new(gc: f64, table: u8) -> Self {
        Params {
            gc, table, st_wt: 4.35, bias: [0.0; 3], type_wt: [0.0; 3], uses_sd: true,
            rbs_wt: [0.0; 28], ups_comp: [[0.0; 4]; 32], mot_wt: vec![0.0; 4 * 4 * 4096],
            no_mot: 0.0, gene_dc: vec![0.0; 4096],
            ups_wt: 0.4, trunc_scale: 1.0, short_eq: 250.0, long_floor: 0.5,
            neutral_unknown: false,
        }
    }

    #[inline]
    pub fn mot(&self, lambda: usize, class: usize, idx: usize) -> f64 {
        self.mot_wt[(lambda * 4 + class) * 4096 + idx]
    }

    pub fn read<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b = vec![0u8; FILE_SIZE];
        r.read_exact(&mut b)?;
        let f = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let i = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let mut p = Params::new(f(0), i(8) as u8);
        p.st_wt = f(16);
        for k in 0..3 {
            p.bias[k] = f(24 + 8 * k);
            p.type_wt[k] = f(48 + 8 * k);
        }
        p.uses_sd = i(72) != 0;
        for k in 0..28 {
            p.rbs_wt[k] = f(80 + 8 * k);
        }
        for s in 0..32 {
            for base in 0..4 {
                p.ups_comp[s][base] = f(304 + 8 * (s * 4 + base));
            }
        }
        for k in 0..(4 * 4 * 4096) {
            p.mot_wt[k] = f(1328 + 8 * k);
        }
        p.no_mot = f(525_616);
        for k in 0..4096 {
            p.gene_dc[k] = f(525_624 + 8 * k);
        }
        Ok(p)
    }

    pub fn write<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let mut b = vec![0u8; FILE_SIZE];
        let mut put = |o: usize, v: f64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        put(0, self.gc);
        put(16, self.st_wt);
        for k in 0..3 {
            put(24 + 8 * k, self.bias[k]);
            put(48 + 8 * k, self.type_wt[k]);
        }
        for k in 0..28 {
            put(80 + 8 * k, self.rbs_wt[k]);
        }
        for s in 0..32 {
            for base in 0..4 {
                put(304 + 8 * (s * 4 + base), self.ups_comp[s][base]);
            }
        }
        for k in 0..(4 * 4 * 4096) {
            put(1328 + 8 * k, self.mot_wt[k]);
        }
        put(525_616, self.no_mot);
        for k in 0..4096 {
            put(525_624 + 8 * k, self.gene_dc[k]);
        }
        b[8..12].copy_from_slice(&(self.table as i32).to_le_bytes());
        b[72..76].copy_from_slice(&(self.uses_sd as i32).to_le_bytes());
        w.write_all(&b)
    }
}
