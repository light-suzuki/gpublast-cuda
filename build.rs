fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(embedded_ptx)");
    println!("cargo:rerun-if-env-changed=GPUBLAST_EMBED_PTX");
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-changed=src/kernels.rs");
    if std::env::var("GPUBLAST_EMBED_PTX").as_deref() == Ok("1") {
        embed();
    }
}

#[path = "src/kernels.rs"]
mod kernels;

fn embed() {
    use std::{env, fs, path::PathBuf};
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut table = String::from("&[\n");
    for (i, program) in kernels::all().enumerate() {
        let ptx = cudarc::nvrtc::compile_ptx(program.source())
            .unwrap_or_else(|err| panic!("NVRTC failed for {program:?}: {err}"));
        fs::write(out.join(format!("kernel-{i}.ptx")), ptx.to_src()).unwrap();
        table.push_str(&format!("    include_str!(\"kernel-{i}.ptx\"),\n"));
    }
    table.push(']');
    fs::write(out.join("ptx.rs"), table).unwrap();
    println!("cargo:rustc-cfg=embedded_ptx");
}
