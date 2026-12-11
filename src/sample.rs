//! Choosing the next token from logits.

pub struct Sampler {
    /// 0 picks the most likely token every time.
    pub temp: f32,
    /// Keep the smallest set of tokens whose probability adds up to this.
    pub top_p: f32,
    /// Consider only this many of the most likely tokens; 0 means all.
    pub top_k: usize,
    /// Above 1, tokens used recently are made less likely, which stops a
    /// small model from going round in circles. 1 changes nothing.
    pub repeat_penalty: f32,
    state: u64,
    adjusted: Vec<f32>,
}

pub fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i)
}

impl Sampler {
    pub fn new(temp: f32, top_p: f32, seed: u64) -> Self {
        // The generator must not start at zero.
        Self { temp, top_p, top_k: 0, repeat_penalty: 1.0, state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, adjusted: Vec::new() }
    }

    /// Uniform in [0, 1). xorshift64*: small, fast, repeatable for a seed.
    pub(crate) fn uniform(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Choose the next token. `recent` holds the latest tokens of the text
    /// so far, used by the repetition penalty.
    pub fn pick(&mut self, logits: &[f32], recent: &[u32]) -> u32 {
        let logits: &[f32] = if self.repeat_penalty != 1.0 && !recent.is_empty() {
            self.adjusted.clear();
            self.adjusted.extend_from_slice(logits);
            for (i, &id) in recent.iter().enumerate() {
                // Once per distinct token, however often it appeared.
                if let Some(l) = self.adjusted.get_mut(id as usize).filter(|_| !recent[..i].contains(&id)) {
                    *l = if *l > 0.0 { *l / self.repeat_penalty } else { *l * self.repeat_penalty };
                }
            }
            &self.adjusted
        } else {
            logits
        };
        if self.temp <= 0.0 {
            return argmax(logits) as u32;
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(u32, f32)> =
            logits.iter().enumerate().map(|(i, &l)| (i as u32, ((l - max) / self.temp).exp())).collect();
        probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if self.top_k > 0 {
            probs.truncate(self.top_k);
        }
        let total: f32 = probs.iter().map(|p| p.1).sum();

        let mut kept = 0.0;
        let mut n = 0;
        while n < probs.len() && kept < self.top_p * total {
            kept += probs[n].1;
            n += 1;
        }
        let mut r = self.uniform() * kept;
        for &(id, p) in &probs[..n] {
            r -= p;
            if r < 0.0 {
                return id;
            }
        }
        probs[0].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_is_repeatable_and_respects_top_p() {
        let logits = [1.0, 3.0, 2.0, 0.5, 2.9];
        let draw = |seed| {
            let mut s = Sampler::new(1.0, 0.95, seed);
            (0..50).map(|_| s.pick(&logits, &[])).collect::<Vec<_>>()
        };
        assert_eq!(draw(7), draw(7), "same seed must give the same tokens");
        assert_ne!(draw(7), draw(8), "different seeds should differ");
        assert!(draw(7).iter().any(|&t| t != 1), "temperature 1 should not always pick the top token");

        assert_eq!(Sampler::new(0.0, 1.0, 1).pick(&logits, &[]), 1, "temperature 0 is greedy");
        let mut tight = Sampler::new(1.0, 0.01, 3);
        assert!((0..50).all(|_| tight.pick(&logits, &[]) == 1), "tiny top-p keeps only the top token");
    }

    #[test]
    fn top_k_and_repetition_penalty() {
        let logits = [1.0, 3.0, 2.0, 0.5, 2.9, -1.0];
        // Only the best token survives top-k of 1, whatever the temperature.
        let mut one = Sampler::new(5.0, 1.0, 9);
        one.top_k = 1;
        assert!((0..50).all(|_| one.pick(&logits, &[]) == 1));
        // With top-k of 2, only the two best ever appear, and both do.
        let mut two = Sampler::new(5.0, 1.0, 9);
        two.top_k = 2;
        let seen: Vec<u32> = (0..200).map(|_| two.pick(&logits, &[])).collect();
        assert!(seen.iter().all(|t| [1, 4].contains(t)) && seen.contains(&1) && seen.contains(&4));

        // A penalty pushes a recently used favourite below the runner-up.
        let mut greedy = Sampler::new(0.0, 1.0, 1);
        greedy.repeat_penalty = 1.5;
        assert_eq!(greedy.pick(&logits, &[]), 1, "nothing recent, nothing penalized");
        assert_eq!(greedy.pick(&logits, &[1]), 4, "3.0 / 1.5 = 2.0, below 2.9");
        assert_eq!(greedy.pick(&logits, &[1, 4, 1, 4]), 2, "each distinct token is penalized once");
        // Negative logits move further down, not up; ids past the vocabulary are ignored.
        assert_eq!(greedy.pick(&[-1.0, -1.2], &[0, 99]), 1);
        let mut off = Sampler::new(0.0, 1.0, 1);
        off.repeat_penalty = 1.0;
        assert_eq!(off.pick(&logits, &[1]), 1, "a penalty of 1 changes nothing");
    }
}
