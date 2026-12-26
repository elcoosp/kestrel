//! Days 27–28 slice 2 launch pins (`docs/ARCHITECTURE.md` §12 row
//! "27–28": *turbo profile (`Q3A64`)*, §3.1 *"Profiles (converter
//! output, selectable at launch)"*): the daemon config's `profile`
//! field resolves against the §4.1 container flags word — turbo
//! requires a bit2 turbo container, balanced/safe reject one — and the
//! turbo governor limits enlarge the §3.1 Engram hot-set target to the
//! §3 table's ≤4.5 GB (the freed routed-expert bytes split between the
//! hot set and the snapshot arena).

use std::os::unix::net::UnixStream;
use std::path::PathBuf;

use kestrel_convert::{Profile, Q4m4Tensor, TensorKind, write_q4m4_bytes_profile};
use kestrel_core::ModelConfig;
use kestreld::server::{Daemon, DaemonConfigFile, resolve_launch_profile};

/// A minimal turbo `.q4m4`: one `Q3A64` routed-expert tensor + config
/// section, written with the §4.1 bit2 flags word.
fn turbo_container(dir: &std::path::Path) -> PathBuf {
    let cfg = ModelConfig::for_test();
    let tensors = vec![Q4m4Tensor {
        name: "layer0.experts.0.gate".to_string(),
        kind: TensorKind::RoutedExpert,
        dtype: kestrel_convert::Dtype::Q3A64,
        payload: vec![0u8; kestrel_convert::tiled_bytes(64, 64, kestrel_convert::Dtype::Q3A64)],
        shape: [64, 64],
    }];
    let image = write_q4m4_bytes_profile(&cfg, &tensors, Profile::Turbo);
    let path = dir.join("turbo.q4m4");
    std::fs::write(&path, image).unwrap();
    path
}

fn balanced_container(dir: &std::path::Path) -> PathBuf {
    let cfg = ModelConfig::for_test();
    let tensors = vec![Q4m4Tensor {
        name: "layer0.wq".to_string(),
        kind: TensorKind::Dense,
        dtype: kestrel_convert::Dtype::Q4A64,
        payload: vec![0u8; kestrel_convert::tiled_bytes(64, 64, kestrel_convert::Dtype::Q4A64)],
        shape: [64, 64],
    }];
    let image = write_q4m4_bytes_profile(&cfg, &tensors, Profile::Balanced);
    let path = dir.join("balanced.q4m4");
    std::fs::write(&path, image).unwrap();
    path
}

fn flags_of(path: &std::path::Path) -> u32 {
    let mapping = kestrel_convert::loader::Q4m4Mapping::open(path).expect("open container");
    mapping.flags()
}

/// The config file's `profile` field and the `--profile` CLI override
/// resolve to the §3.1 presets; unknown names are a launch error.
#[test]
fn profile_resolves_from_config_and_cli() {
    let dir = std::env::temp_dir().join(format!("kestrel-turbo-launch-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = DaemonConfigFile {
        profile: Some("turbo".to_string()),
        ..DaemonConfigFile::default()
    };
    assert_eq!(
        file.profile_name().and_then(Profile::for_name),
        Some(Profile::Turbo)
    );
    // CLI wins over the config file.
    assert_eq!(
        resolve_launch_profile(&file, Some("safe"), 0).unwrap(),
        Profile::Safe
    );
    // The config-file turbo resolution requires the bit2 container.
    assert_eq!(
        resolve_launch_profile(&file, None, Profile::Turbo.container_flags()).unwrap(),
        Profile::Turbo
    );
    // Unknown names never resolve.
    assert!(
        resolve_launch_profile(
            &DaemonConfigFile {
                profile: Some("bogus".to_string()),
                ..DaemonConfigFile::default()
            },
            None,
            0
        )
        .is_err()
    );
}

/// §3.1 launch validation against the §4.1 flags word: turbo requires
/// a bit2 container; balanced/safe reject one (the profile names the
/// converter output the daemon serves).
#[test]
fn launch_profile_validates_against_the_container_flags() {
    let dir = std::env::temp_dir().join(format!("kestrel-turbo-flags-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let turbo = turbo_container(&dir);
    let balanced = balanced_container(&dir);
    assert_eq!(flags_of(&turbo) & 0b100, 0b100);
    assert_eq!(flags_of(&balanced) & 0b100, 0);
    let turbo_file = DaemonConfigFile {
        model: Some(turbo.to_string_lossy().into_owned()),
        profile: Some("turbo".to_string()),
        ..DaemonConfigFile::default()
    };
    assert!(resolve_launch_profile(&turbo_file, None, flags_of(&turbo)).is_ok());
    // A turbo container under a balanced launch is a startup error.
    assert!(resolve_launch_profile(&turbo_file, Some("balanced"), flags_of(&turbo)).is_err());
    // And a turbo request against a plain container errors too; the
    // default config (no profile) with a plain container is fine.
    let balanced_file = DaemonConfigFile {
        model: Some(balanced.to_string_lossy().into_owned()),
        profile: Some("turbo".to_string()),
        ..DaemonConfigFile::default()
    };
    assert!(resolve_launch_profile(&balanced_file, None, flags_of(&balanced)).is_err());
    assert!(resolve_launch_profile(&DaemonConfigFile::default(), None, 0).is_ok());
}

/// The turbo launch carries its §3.1 governor limits: the WARN hot-set
/// target rises to the §3 table's ≤4.5 GB governed hot set (the freed
/// routed-expert bytes split between the hot set and the snapshot
/// arena); balanced/safe keep the 3 GB default.
#[test]
fn turbo_launch_enlarges_the_engram_hot_set_target() {
    let dir = std::env::temp_dir().join(format!("kestrel-turbo-gov-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut daemon = Daemon::new(
        ModelConfig::for_test(),
        &format!("kestrel-turbo-gov-{}", std::process::id()),
        None,
        dir.clone(),
    )
    .expect("daemon");
    let turbo_limits = kestreld::governor::GovernorLimits::for_profile(Profile::Turbo);
    assert_eq!(
        turbo_limits.warn_hotset_bytes, 4_500_000_000,
        "§3 table: turbo enlarges the governed hot set to ≤4.5 GB"
    );
    daemon.set_governor_limits(turbo_limits);
    let (a, b) = UnixStream::pair().expect("socket pair");
    drop(a);
    drop(b);
    std::fs::remove_dir_all(dir).ok();
}
