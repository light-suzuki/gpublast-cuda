//! Nucleotide seed lengths and gap costs for the three CUDA presets.
use crate::search::Options;

#[derive(Clone, Copy, Debug)]
pub enum Preset {
    Blastn,
    Megablast,
    BlastnShort,
}

impl Preset {
    pub fn apply(self, options: &mut Options) {
        let (word, reward, penalty, open, extend) = match self {
            Self::Blastn => (11, 2, 3, 7, 2),
            Self::Megablast => (28, 1, 2, 3, 1),
            Self::BlastnShort => (7, 1, 3, 7, 2),
        };
        options.word_size = word;
        options.scoring.reward = reward;
        options.scoring.penalty = penalty;
        options.scoring.gap_open = open;
        options.scoring.gap_extend = extend;
    }
}
