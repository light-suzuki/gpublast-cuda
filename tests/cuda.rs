//! Device tests are opt-in. Host CI must not substitute a software backend.
use std::{fs, path::Path, process::Command};

fn cli(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_gpublast-cuda"));
    cmd.current_dir(dir);
    cmd
}

fn build(dir: &Path, kind: &str, input: &str, dest: &str) {
    let output = cli(dir)
        .args(["db", "build", "--type", kind, "-i", input, "-o", dest])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn fixture() -> tempfile::TempDir {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fs::write(
        dir.join("dna.fa"),
        b">dna\nATGGCTTTTGACTGGCAAGGTCCTACCTTTAACGAGTACGGT\n",
    )
    .unwrap();
    fs::write(dir.join("aa.fa"), b">aa\nMAFDWQGPTFNEYG\n").unwrap();
    build(dir, "nucleotide", "dna.fa", "dna.db");
    build(dir, "protein", "aa.fa", "aa.db");
    build(dir, "translated", "dna.fa", "translated.db");
    temp
}

const CASES: [(&str, &str, &str); 7] = [
    ("blastn", "dna.fa", "dna.db"),
    ("megablast", "dna.fa", "dna.db"),
    ("blastn-short", "dna.fa", "dna.db"),
    ("blastp", "aa.fa", "aa.db"),
    ("blastx", "dna.fa", "aa.db"),
    ("tblastn", "aa.fa", "translated.db"),
    ("tblastx", "dna.fa", "translated.db"),
];

#[test]
#[ignore = "requires a CUDA device and driver"]
fn all_seven_tasks_find_the_exact_target() {
    let temp = fixture();
    let dir = temp.path();
    for (task, q, db) in CASES {
        let stats = format!("{task}.json");
        let output = cli(dir)
            .args([
                task, "-q", q, "-d", db, "--outfmt", "6", "--stats", &stats, "-N", "1",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{task}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let fields: Vec<_> = text
            .lines()
            .next()
            .expect("expected a top hit")
            .split('\t')
            .collect();
        assert_eq!(fields.len(), 12);
        assert_eq!(fields[0], if q == "aa.fa" { "aa" } else { "dna" });
        assert_eq!(fields[1], if db == "aa.db" { "aa" } else { "dna" });
        assert_eq!(fields[2], "100.000000", "{task}");
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join(stats)).unwrap()).unwrap();
        assert_eq!(report["task"], task);
        assert_eq!(report["backend"], "cuda");
        if db == "dna.db" {
            assert_eq!(report["search"]["dp_cpu_fallback"], 0);
            assert_eq!(report["search"]["anchor_backend"], "cuda");
            assert!(report["search"]["anchor_h2d_bytes"].as_u64().unwrap() > 0);
            assert!(report["search"]["seed_count"].as_u64().unwrap() > 0);
        } else {
            assert!(report["score_cells"].as_u64().unwrap() > 0);
        }
    }
}

#[test]
#[ignore = "checks the CUDA loader with all devices hidden"]
fn hidden_device_never_writes_results() {
    let temp = fixture();
    let dir = temp.path();
    for (task, q, db) in CASES {
        let output = cli(dir)
            .env("CUDA_VISIBLE_DEVICES", "-1")
            .args([
                task,
                "-q",
                q,
                "-d",
                db,
                "-o",
                "result.tsv",
                "--stats",
                "run.json",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{task}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("CUDA"),
            "{task}"
        );
        assert!(output.stdout.is_empty());
        assert!(!dir.join("result.tsv").exists() && !dir.join("run.json").exists());
    }
}
