//! Deterministic RNG per engine_spec §E8.
//! MUST match `qtresearch/rng.py` bit-exactly.

pub const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
pub const TWO_POW_M53: f64 = 1.1102230246251565404236316680908203125e-16; // 2^-53 exact

#[inline]
pub fn mix64(x: u64) -> u64 {
    // Pure mixing round (NO state increment here; only next_u64 advances state).
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// seed_ep = mix64(base_seed XOR episode_id); result becomes stream state.
/// NOTE: this mirrors Python `derive_episode_seed`, which applies one mixing round
/// where the state increment is *included* in the round.
pub fn derive_episode_seed(base_seed: u64, episode_id: u64) -> u64 {
    mix64(base_seed ^ episode_id)
}

pub struct SplitMix64 {
    pub state: u64,
}

impl SplitMix64 {
    pub fn new(state: u64) -> Self {
        SplitMix64 { state }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform [0, 1): (u64 >> 11) * 2^-53
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * TWO_POW_M53
    }

    /// Box-Muller z1; consumes exactly 2 uniforms. u1 floored at 2^-53.
    pub fn next_gauss(&mut self) -> f64 {
        let mut u1 = self.next_f64();
        let u2 = self.next_f64();
        if u1 < TWO_POW_M53 {
            u1 = TWO_POW_M53;
        }
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + self.next_f64() * (high - low)
    }

    /// Uniform integer in [low, high] inclusive.
    pub fn uniform_int(&mut self, low: i64, high: i64) -> i64 {
        let span = (high - low + 1) as f64;
        let v = low + (self.next_f64() * span) as i64;
        v.clamp(low, high)
    }

    pub fn choice_index(&mut self, n: usize) -> usize {
        self.uniform_int(0, n as i64 - 1) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_answers_match_python() {
        // Python: SplitMix64(derive_episode_seed(42, 7))
        let seed = derive_episode_seed(42, 7);
        assert_eq!(seed, 13672846375540944515);
        let mut r = SplitMix64::new(seed);
        let first5: Vec<u64> = (0..5).map(|_| r.next_u64()).collect();
        assert_eq!(first5[0], 0x26fe794c23ea38d9);
        assert_eq!(first5[1], 0x39e4fdeb191503aa);
        assert_eq!(first5[2], 0x4c571a37804d1b1f);
        assert_eq!(first5[3], 0x84d32e5a338640cb);
        assert_eq!(first5[4], 0xf25b3f743cabd5f7);
    }

    #[test]
    fn gauss_matches_python() {
        // Python: first3 gauss = [0.2896227613156542, -1.544725267181949, -0.2975546780354582]
        let mut r = SplitMix64::new(derive_episode_seed(42, 7));
        let g: Vec<f64> = (0..3).map(|_| r.next_gauss()).collect();
        assert!((g[0] - 0.2896227613156542).abs() < 1e-15);
        assert!((g[1] - (-1.544725267181949)).abs() < 1e-15);
        assert!((g[2] - (-0.2975546780354582)).abs() < 1e-15);
    }
}
