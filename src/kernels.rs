//! A single list of CUDA programs for runtime and distribution builds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Program {
    Seed,
    Protein,
    Banded(usize),
}

pub const MAX_CHUNKS: usize = 16;

pub fn all() -> impl Iterator<Item = Program> {
    [Program::Seed, Program::Protein]
        .into_iter()
        .chain((1..=MAX_CHUNKS).map(Program::Banded))
}

impl Program {
    // Only the build script needs source in a distribution build.
    #[allow(dead_code)]
    pub fn source(self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::Seed => include_str!("../cuda/exact_seed.cu").into(),
            Self::Protein => include_str!("../cuda/protein.cu").into(),
            Self::Banded(n) => format!(
                "#define CHUNKS {n}\n{}",
                include_str!("../cuda/banded_dp.cu")
            )
            .into(),
        }
    }
}
