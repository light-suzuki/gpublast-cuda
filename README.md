# GPUBLAST-CUDA

[日本語の使い方](README.ja.md) · [Releases](https://github.com/light-suzuki/gpublast-cuda/releases) · [MIT license](LICENSE)

Run local nucleotide, protein and translated searches on an NVIDIA GPU. The program takes FASTA or gzip FASTA, writes tabular results or JSON, and reports the work done on the device. It has no external search engine dependencies.

For automatic selection between CUDA, BLAST+ and minimap2, use [SeqRoute](https://github.com/light-suzuki/seqroute). For NCBI E-values or a complete BLAST+ result, run BLAST+ with the required task and settings. GPUBLAST-CUDA is an independent implementation. It does not guarantee the same hits, ranking or statistics as NCBI BLAST+.

## First search

The Windows and Linux release binaries include PTX. Check for
`"embedded_ptx": true` in `doctor --json`. You need a compatible NVIDIA
driver and GPU. You can run the binaries without NVRTC, BLAST+ or minimap2.

With `gpublast-cuda` on your PATH, run these commands in a directory containing a reference and a query FASTA. On Windows you can use `.\gpublast-cuda.exe` in its directory. Use `./gpublast-cuda` on Linux.

```sh
gpublast-cuda doctor --json
gpublast-cuda db build -i genome.fa -o genome.db
gpublast-cuda doctor -d genome.db --bench
gpublast-cuda blastn -d genome.db -q queries.fa -o hits.tsv --stats run.json
```

The first `doctor` call checks driver access, free and total VRAM, and the selected device. PCIe details are included when available from `nvidia-smi`. The optional `--bench` measures host-to-device transfer. The memory estimate excludes variable query buffers and CUDA context overhead. Use `--device 1` to select the second visible device.

## Commands

| Task | Query | Reference supplied with `-d` |
|---|---|---|
| `blastn` | DNA | Nucleotide DB, default seed length 11 |
| `megablast` | Similar DNA | Nucleotide DB, default seed length 28 |
| `blastn-short` | Short DNA | Nucleotide DB, default seed length 7 |
| `blastp` | Protein | Protein FASTA or protein DB |
| `blastx` | DNA translated in six frames | Protein FASTA or protein DB |
| `tblastn` | Protein | DNA FASTA or translated DB |
| `tblastx` | DNA translated in six frames | DNA FASTA or translated DB |

Nucleotide databases are directories. Protein and pretranslated databases are files. You can also supply a subject FASTA directly to the last four tasks.

```sh
gpublast-cuda db build --type protein -i proteins.faa -o proteins.db
gpublast-cuda db build --type translated -i regions.fa -o translated.db
gpublast-cuda db verify -d proteins.db
gpublast-cuda blastp -d proteins.db -q peptides.faa -N 5 --outfmt 6 -o proteins.tsv
gpublast-cuda blastx -d proteins.faa -q transcripts.fa --outfmt json -o translated.json
gpublast-cuda tblastn -d translated.db -q peptides.faa -o regions.tsv
gpublast-cuda tblastx -d regions.fa -q transcripts.fa -o frame-pairs.tsv
```

- Use unique FASTA identifiers. Existing files are protected. Omit `-o` to print the result to standard output.
- The default TSV includes a header, one-based inclusive coordinates, frame numbers, CIGAR and `log10_evalue`. `--outfmt 6` selects the usual 12 columns without a header. `--outfmt json` writes an array.
- `-N` limits the number of distinct subjects per query to 50 by default. Use `-N 0` to disable this limit. `-e` applies an inclusive upper limit to estimated E-values. `--min-identity` and `--min-coverage` take percentages. See each command's `--help` for limits.
- Each search requires CUDA. Failure to initialize CUDA, insufficient GPU memory, failed alignment or exceeding a hard limit stops the command. No CPU search takes over. The host handles input, indexing, translation, sorting, output and some statistical calculations.
- DNA search uses CUDA for word scanning, ungapped X-drop and banded gapped extension. The limit for a single diagonal is 1,048,576 seeds. Missing seeds or a narrow band can exclude a match. `--max-word-occurrences` can omit repetitive seeds and reduce sensitivity. In a statistics report, `search.anchor_h2d_bytes` counts bytes uploaded for ungapped extension, including all seed tiles. It measures traffic over the full search, which can exceed peak GPU memory.
- Protein searches use CUDA Smith–Waterman, BLOSUM62 and gap costs of 11 plus the gap length. They return the best qualifying alignment per subject across frames. Pair sizes are limited to 134,217,728 cells. `--fast` applies a tripeptide screen that can miss distant matches. Use smaller subject regions for long translated searches.

## Build and test

Use Rust 1.88 or newer on a 64-bit host. The standard build loads the NVIDIA driver and NVRTC dynamically. Distribution builds can embed PTX at build time, which removes the runtime NVRTC dependency. Every search still requires a compatible CUDA driver and device.

```sh
cargo build --locked --release
cargo test --locked --all-targets
```

For a build with embedded kernels, make the NVRTC shared library available and set `GPUBLAST_EMBED_PTX=1` before building. In PowerShell use `$env:GPUBLAST_EMBED_PTX = "1"`. On a CUDA host the following commands exercise all seven search tasks, then check that hiding the device leaves no result files.

```sh
cargo test --locked --test cuda all_seven_tasks_find_the_exact_target -- --ignored
cargo test --locked --test cuda hidden_device_never_writes_results -- --ignored
```

## Origin

This standalone engine was extracted from [the GPUBLAST source at a40201f](https://github.com/light-suzuki/seqroute/commit/a40201fc939d1a60a497d3303a2285c55731bb80). It retains the original [MIT license](LICENSE). The scoring tables and E-value equations are credited in [the sequence module](src/protein/sequence.rs) and [the statistics module](src/evalue.rs).
