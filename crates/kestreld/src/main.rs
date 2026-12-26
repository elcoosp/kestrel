//! kestreld binary: spec daemon entry point.
//!
//! Default (no args): legacy smoke check (SHM creation + summary), exits.
//! With `--config <daemon.json> --ctl <sock>`: binds the control socket
//! and serves clients until a Shutdown frame arrives.
//! `--smoke` forces the smoke path even with other args absent.

use std::io;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use kestreld::server::{Daemon, DaemonConfigFile, resolve_launch_profile};

fn smoke() -> ExitCode {
    let ps = kestrel_shm::transport::detect_page_size();
    println!("1. Page size: {ps} bytes");
    let shm_set = match kestrel_shm::transport::create_and_unlink() {
        Ok(set) => set,
        Err(e) => {
            eprintln!("error: failed to create shared memory: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "2. Shared memory: 1 mapping of {} bytes ({} logical sub-regions)",
        shm_set.total_bytes(),
        kestreld::constants::NUM_SHM_REGIONS
    );
    println!("kestreld smoke check passed.");
    ExitCode::SUCCESS
}

fn arg_value(name: &str) -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == name {
            return args.next();
        }
    }
    None
}

fn has_flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

/// Load `model` (.q4m4) at startup through the real §4.1 container
/// loader (magic, version, checksums, section alignment); when an
/// expected hash is configured it must match the container's
/// config-compat hash (§2.1). The loaded mapping (with its §4.3 Engram
/// section, when present) hands to the daemon for the Days 13–16
/// Engram tier (§6.2 gather + §3.1 governor evictions).
fn load_model_mapping(
    file: &DaemonConfigFile,
) -> Result<Option<std::sync::Arc<kestrel_convert::loader::Q4m4Mapping>>, String> {
    let Some(model_path) = &file.model else {
        return Ok(None);
    };
    match kestrel_convert::loader::Q4m4Mapping::open(Path::new(model_path)) {
        Ok(mapping) => {
            if let Some(expected) = file.expected_hash()
                && mapping.config_hash() != &expected
            {
                Err(format!(
                    "error: model {model_path} config hash does not match expected_hash_hex"
                ))
            } else {
                Ok(Some(std::sync::Arc::new(mapping)))
            }
        }
        Err(e) => Err(format!("error: cannot load model {model_path}: {e}")),
    }
}

/// Construct the daemon (config, checkpoint dir, and the loaded
/// container's Days 13–16 Engram tier: the §6.2 gather + §3.1
/// governor's hot-set evictions). `profile` is the resolved §3.1
/// launch profile: turbo applies its governor limits (the freed
/// routed-expert bytes enlarge the §3 hot-set target).
fn build_daemon(
    model_config: kestrel_core::ModelConfig,
    file: &DaemonConfigFile,
    mapping: Option<Arc<kestrel_convert::loader::Q4m4Mapping>>,
    checkpoint_dir: PathBuf,
    profile: kestrel_convert::Profile,
) -> io::Result<Daemon> {
    let mut daemon = Daemon::new(
        model_config,
        "/kestrel-main",
        file.expected_hash(),
        checkpoint_dir,
    )?;
    if let Some(mapping) = mapping {
        daemon.attach_engram_mapping(mapping);
    }
    // §8.5 periodic checkpoint interval (0 disables the periodic
    // writer; explicit `Checkpoint` frames always work).
    if let Some(secs) = file.checkpoint_interval_secs {
        daemon.set_checkpoint_interval(secs);
    }
    // §3.1 profile governor limits (turbo's freed bytes enlarge the
    // governed Engram hot set to the §3 table's ≤4.5 GB).
    daemon.set_governor_limits(kestreld::governor::GovernorLimits::for_profile(profile));
    Ok(daemon)
}

/// §3.1 "Profiles (converter output, selectable at launch)": resolve
/// the launch profile (`--profile` override, else the config file,
/// else balanced) against the loaded container's §4.1 flags word
/// (turbo ⇔ bit2). `None` for the mapping means no container loaded
/// (flags 0).
fn resolve_profile_or_fail(
    file: &DaemonConfigFile,
    mapping: Option<&Arc<kestrel_convert::loader::Q4m4Mapping>>,
) -> Option<kestrel_convert::Profile> {
    let container_flags = mapping.map_or(0, |m| m.flags());
    let cli = arg_value("--profile");
    match resolve_launch_profile(file, cli.as_deref(), container_flags) {
        Ok(p) => {
            println!("kestreld launch profile: {} (§3.1)", profile_name(p));
            Some(p)
        }
        Err(msg) => {
            eprintln!("{msg}");
            None
        }
    }
}

fn serve(config_path: Option<String>, ctl_override: Option<String>) -> ExitCode {
    let file = match config_path {
        Some(path) => match DaemonConfigFile::load(Path::new(&path)) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("error: cannot load daemon config {path}: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => DaemonConfigFile::default(),
    };
    let model_config = match &file.model_config {
        Some(path) => {
            let text = match std::fs::read_to_string(path) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("error: cannot read model config {path}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match kestrel_core::ModelConfig::from_json_str(&text) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error: bad model config {path}: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        None => kestrel_core::ModelConfig::default(),
    };
    let mapping = match load_model_mapping(&file) {
        Ok(m) => m,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };
    // §3.1 "Profiles (converter output, selectable at launch)": the
    // resolved profile must agree with the container's §4.1 flags word
    // (turbo ⇔ bit2), then drives the governor's hot-set limits.
    let Some(profile) = resolve_profile_or_fail(&file, mapping.as_ref()) else {
        return ExitCode::FAILURE;
    };
    let ctl_path: PathBuf = ctl_override
        .map(PathBuf::from)
        .or_else(|| file.ctl_sock.clone().map(PathBuf::from))
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
            PathBuf::from(home).join(".kestrel/run/ctl.sock")
        });
    if let Some(parent) = ctl_path.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            eprintln!("error: cannot create {}", parent.display());
            return ExitCode::FAILURE;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let checkpoint_dir = if let Some(dir) = &file.checkpoint_dir {
        PathBuf::from(dir)
    } else {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".kestrel/checkpoints")
    };
    if std::fs::create_dir_all(&checkpoint_dir).is_err() {
        eprintln!(
            "error: cannot create checkpoint dir {}",
            checkpoint_dir.display()
        );
        return ExitCode::FAILURE;
    }
    let mut daemon = match build_daemon(model_config, &file, mapping, checkpoint_dir, profile) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: daemon init failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let listener = match UnixListener::bind(&ctl_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot bind {}: {e}", ctl_path.display());
            return ExitCode::FAILURE;
        }
    };
    println!("kestreld serving on {}", ctl_path.display());
    match daemon.serve_listener(&listener) {
        Ok(()) => {
            let _ = std::fs::remove_file(&ctl_path);
            println!("kestreld shut down cleanly.");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: serve loop failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let config = arg_value("--config");
    let ctl = arg_value("--ctl");
    if has_flag("--smoke") || (config.is_none() && ctl.is_none()) {
        return smoke();
    }
    serve(config, ctl)
}

/// The §3.1 profile's launch name (for the startup banner).
fn profile_name(profile: kestrel_convert::Profile) -> &'static str {
    match profile {
        kestrel_convert::Profile::Balanced => "balanced",
        kestrel_convert::Profile::Turbo => "turbo",
        kestrel_convert::Profile::Safe => "safe",
    }
}
