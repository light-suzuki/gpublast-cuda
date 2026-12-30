//! Standalone CUDA sequence search. Search and extension fail if CUDA is unavailable.
pub mod align;
pub mod cuda;
pub mod db;
pub mod evalue;
pub mod fasta;
mod kernels;
pub mod memory;
pub mod search;
pub mod seed;
pub mod significance;
