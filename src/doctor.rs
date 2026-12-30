//! CUDA diagnostics. Probe the context selected by CUDA_VISIBLE_DEVICES.
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::path::PathBuf;

#[derive(clap::Args, Debug)]
pub(super) struct Args {
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Measure synchronous host-to-device copies, including staging.
    #[arg(long)]
    bench: bool,
    /// Estimate fixed CUDA buffers from a GPUBLAST nucleotide database.
    #[arg(short, long)]
    db: Option<PathBuf>,
    /// Emit a machine-readable report.
    #[arg(long)]
    json: bool,
}

fn probe(args: &Args) -> Result<Value> {
    use cudarc::driver::CudaContext;
    use std::{process::Command, time::Instant};

    gpublast_cuda::cuda::check_runtime()?;
    let ctx = CudaContext::new(args.device)?;
    let (major, minor) = ctx.compute_capability()?;
    let (free, total) = ctx.mem_get_info()?;
    let mut gpu = json!({
        "name": ctx.name()?,
        "compute_capability": format!("{major}.{minor}"),
        "free_bytes": free, "total_bytes": total,
    });
    if args.bench {
        let host = vec![0xa5u8; 64 << 20];
        let stream = ctx.default_stream();
        let mut buf = stream.clone_htod(&host)?;
        stream.synchronize()?;
        let start = Instant::now();
        for _ in 0..5 {
            stream.memcpy_htod(&host, &mut buf)?;
        }
        stream.synchronize()?;
        gpu["host_to_device_gb_s"] =
            json!(host.len() as f64 * 5e-9 / start.elapsed().as_secs_f64());
    }
    // The CUDA ordinal need not be the physical nvidia-smi index.
    if let Ok(uuid) = ctx.uuid() {
        let mut id = String::from("--id=GPU-");
        for (i, b) in uuid.bytes.iter().enumerate() {
            if matches!(i, 4 | 6 | 8 | 10) {
                id.push('-');
            }
            id.push_str(&format!("{:02x}", *b as u8));
        }
        if let Ok(out) = Command::new("nvidia-smi")
            .args([id.as_str(), "--query-gpu=driver_version,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader,nounits"])
            .output()
        {
            let row = String::from_utf8_lossy(&out.stdout);
            let fields: Vec<_> = row.trim().split(',').map(str::trim).collect();
            if out.status.success() && fields.len() == 5 {
                gpu["driver_version"] = json!(fields[0]);
                for (name, value) in ["pcie_gen", "pcie_width", "pcie_gen_max", "pcie_width_max"]
                    .into_iter().zip(&fields[1..])
                {
                    gpu[name] = json!(value.parse::<u32>().ok());
                }
            }
        }
    }
    Ok(gpu)
}

pub(super) fn run(args: Args) -> Result<()> {
    let mut report = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "cuda_compiled": true,
        "embedded_ptx": cfg!(embedded_ptx),
        "device": args.device,
    });
    if let Some(db) = &args.db {
        let m = gpublast_cuda::db::load_manifest(db)?;
        let tile = gpublast_cuda::search::Options::default().scan_tile;
        let floor = gpublast_cuda::memory::MemoryPlan::scan_floor(m.total_bases, tile, true);
        report["reference_bases"] = json!(m.total_bases);
        report["reference_bytes"] = json!(floor.database_bytes);
        report["scan_tile"] = json!(tile);
        report["scan_scratch_bytes"] = json!(floor.scratch_bytes);
        report["ungapped_floor_bytes"] = json!(floor.database_bytes + floor.scratch_bytes);
        report["gapped_floor_bytes"] = json!(floor.required());
    }
    let gpu = probe(&args);
    report["ready"] = json!(gpu.is_ok());
    match gpu {
        Ok(data) => {
            if let (Some(bytes), Some(rate)) = (
                report["reference_bytes"].as_u64(),
                data["host_to_device_gb_s"].as_f64(),
            ) {
                report["estimated_reference_upload_ms"] = json!(bytes as f64 / (rate * 1e6));
            }
            report["gpu"] = data;
        }
        Err(err) => report["error"] = json!(format!("{err:#}")),
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("GPUBLAST-CUDA {}", env!("CARGO_PKG_VERSION"));
        println!("Embedded PTX: {}", cfg!(embedded_ptx));
        if let Some(error) = report["error"].as_str() {
            println!("Device {} unavailable: {error}", args.device);
        } else {
            let gpu = &report["gpu"];
            let mib = |v: &Value| v.as_u64().unwrap_or(0) >> 20;
            println!(
                "Device {}: {} (sm {})",
                args.device,
                gpu["name"].as_str().unwrap_or("?"),
                gpu["compute_capability"].as_str().unwrap_or("?")
            );
            println!(
                "VRAM: {} MiB free of {} MiB",
                mib(&gpu["free_bytes"]),
                mib(&gpu["total_bytes"])
            );
            if let (Some(gen), Some(width)) = (gpu["pcie_gen"].as_u64(), gpu["pcie_width"].as_u64())
            {
                println!("PCIe now: Gen {gen} x{width} (link speed can fall while idle)");
            }
            if let Some(rate) = gpu["host_to_device_gb_s"].as_f64() {
                println!("Host to device: {rate:.2} GB/s (5 x 64 MiB, pageable memory)");
            }
        }
        if let Some(n) = report["reference_bytes"].as_u64() {
            println!("Reference: {n} bytes including the ambiguity mask");
            let mib = |key: &str| report[key].as_u64().unwrap_or_default() as f64 / 1_048_576.;
            println!(
                "Default fixed buffer budget: {:.1} MiB ungapped, {:.1} MiB gapped",
                mib("ungapped_floor_bytes"),
                mib("gapped_floor_bytes")
            );
            println!("Allow extra VRAM for queries, dictionary, masks and CUDA context.");
            if let Some(time) = report["estimated_reference_upload_ms"].as_f64() {
                println!("Estimated reference transfer: {time:.2} ms excluding disk I/O and setup");
            }
        }
    }
    ensure!(report["ready"] == true, "CUDA device unavailable");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn default_nucleotide_floor_rounds_up_packed_bases_and_masks() {
        let plan = gpublast_cuda::memory::MemoryPlan::scan_floor(9, 4_194_304, true);
        assert_eq!(plan.database_bytes, 5);
        assert_eq!(plan.scratch_bytes, (32 << 20) + 4);
        assert_eq!(plan.required(), (1056 << 20) + 9);
    }
}
