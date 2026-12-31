use super::*;
use crate::topology::{TopologyCliArgs, build_worker_args, build_worker_args_with_token};
use rk_abi::{SF_COMM_PCIE_P2P, SF_KV_GROUP_UNEVEN_SPLIT, TopologyConfig};
use rk_tokenizer::ThinkTags;
use std::net::SocketAddr;

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|v| (*v).to_string()).collect()
}

#[test]
fn parses_drafter_and_spec_mode_flags() {
    let args = parse_args(&s(&[
        "--core",
        "mock",
        "--drafter",
        "mock",
        "--spec-mode",
        "draft",
        "--max-batch-size",
        "8",
        "--port",
        "9090",
    ]))
    .expect("parse args")
    .expect("serve args");
    assert_eq!(args.drafter.as_deref(), Some("mock"));
    assert_eq!(args.spec_mode, Some(SpecMode::Draft));
    assert_eq!(args.max_batch_size, Some(8));
    assert_eq!(args.port, Some(9090));

    let err = parse_args(&s(&["--spec-mode", "bogus"])).unwrap_err();
    assert!(err.contains("invalid spec mode"));
}

#[test]
fn cli_flags_override_manifest_and_profile_defaults() {
    let manifest = Manifest::parse_with_base(
        r#"
            [core]
            library = "libdemo.so"
            spec_mode = "draft"
            [serve]
            port = 8123
            max_batch_size = 6
            "#,
        Path::new("."),
    )
    .unwrap();
    let prof = HardwareProfile::parse(
        r#"
            [scheduler]
            max_batch_size = 4
            max_context_tokens = 8192
            spec_mode = "mtp"
            drafter = "mock"
            "#,
    )
    .unwrap();

    // Manifest wins over profile, profile fills unset values.
    let r1 = resolve_serve_config(&ServeArgs::default(), Some(&manifest), Some(&prof)).unwrap();
    assert_eq!(r1.core, "libdemo.so");
    assert_eq!(r1.port, 8123);
    assert_eq!(r1.max_batch_size, 6);
    assert_eq!(r1.max_context_tokens, 8192);
    assert_eq!(r1.spec_mode, SpecMode::Draft);
    assert_eq!(r1.drafter_spec.as_deref(), Some("mock"));

    // Explicit CLI flags win over both manifest and profile.
    let cli = parse_args(&s(&[
        "--core",
        "mock",
        "--max-batch-size",
        "12",
        "--spec-mode",
        "off",
        "--drafter",
        "none",
    ]))
    .unwrap()
    .unwrap();
    let r2 = resolve_serve_config(&cli, Some(&manifest), Some(&prof)).unwrap();
    assert_eq!(r2.core, "mock");
    assert_eq!(r2.max_batch_size, 12);
    assert_eq!(r2.max_context_tokens, 8192);
    assert_eq!(r2.spec_mode, SpecMode::Off);
    assert_eq!(r2.drafter_spec, None);
    assert!(build_drafter_config(r2.spec_mode, r2.drafter_spec.as_deref()).is_none());

    let d = build_drafter_config(SpecMode::Auto, Some("mock")).expect("drafter cfg");
    assert_eq!(d.drafter_dir, "mock/drafter");
}

#[test]
fn parses_tokenizer_and_think_tags_cli_flags_and_manifest_defaults() {
    let cli = parse_args(&s(&[
        "--core",
        "mock",
        "--tokenizer",
        "/tmp/custom-tok",
        "--think-tags",
        "<thought>,</thought>",
    ]))
    .expect("parse flags")
    .expect("serve args");
    assert_eq!(cli.tokenizer.as_deref(), Some("/tmp/custom-tok"));
    assert_eq!(
        cli.think_tags,
        Some(Some(ThinkTags::new("<thought>", "</thought>")))
    );

    let disabled = parse_args(&s(&["--think-tags", "none"]))
        .expect("parse none")
        .expect("args");
    assert_eq!(disabled.think_tags, Some(None));

    let bad = parse_args(&s(&["--think-tags", "missing-comma"])).unwrap_err();
    assert!(bad.contains("invalid --think-tags"), "got {bad}");

    let manifest = Manifest::parse_with_base(
        "[core]\nlibrary = \"mock\"\ntokenizer = \"alt-tok\"\n",
        Path::new("proj"),
    )
    .unwrap();
    let resolved = resolve_serve_config(&ServeArgs::default(), Some(&manifest), None).unwrap();
    assert_eq!(resolved.tokenizer.as_deref(), Some("proj/alt-tok"));
    let overridden = resolve_serve_config(&cli, Some(&manifest), None).unwrap();
    assert_eq!(overridden.tokenizer.as_deref(), Some("/tmp/custom-tok"));
    assert_eq!(
        overridden.think_tags,
        Some(Some(ThinkTags::new("<thought>", "</thought>")))
    );
}

#[test]
fn parses_hardening_flags_and_rejects_zero_pending_cap() {
    let cli = parse_args(&s(&[
        "--core",
        "mock",
        "--allow-teacher-force",
        "--reload-allowed-dir",
        "/opt/cores",
        "--reload-allowed-dir",
        "/opt/models",
        "--max-pending-requests",
        "64",
        "--rendezvous-token",
        "s3cr3t",
    ]))
    .expect("parse hardening flags")
    .expect("args");
    assert_eq!(cli.allow_teacher_force, Some(true));
    assert_eq!(cli.reload_allowed_dirs, vec!["/opt/cores", "/opt/models"]);
    assert_eq!(cli.max_pending_requests, Some(64));
    assert_eq!(cli.topology.rendezvous_token.as_deref(), Some("s3cr3t"));

    let resolved = resolve_serve_config(&cli, None, None).expect("resolve");
    assert_eq!(resolved.allow_teacher_force, Some(true));
    assert_eq!(
        resolved.reload_allowed_dirs,
        vec![PathBuf::from("/opt/cores"), PathBuf::from("/opt/models")]
    );
    assert_eq!(resolved.max_pending_requests, Some(64));

    let zero_cli = parse_args(&s(&["--max-pending-requests", "0"]))
        .expect("parse 0")
        .expect("args");
    let err = resolve_serve_config(&zero_cli, None, None).unwrap_err();
    assert!(err.contains("--max-pending-requests must be >= 1"), "{err}");
}

#[test]
fn resolve_topology_preserves_manifest_uneven_split_kv_group_fields() {
    let manifest = Manifest::parse_with_base(
        r#"
            [core]
            library = "mock"
            [topology]
            tp_size = 2
            world_size = 2
            comm_transport = "pcie_p2p"
            kv_group_mode = "uneven_split"
            kv_group_start = 2
            kv_group_count = 4
            "#,
        Path::new("."),
    )
    .expect("parse manifest");

    let resolved = resolve_topology(
        &TopologyCliArgs::default(),
        Some(&manifest),
        None,
        0,
        true,
        false,
    )
    .expect("resolve uneven_split topology");
    let topo = resolved.topology.expect("distributed topology");
    assert_eq!(topo.kv_group_mode, SF_KV_GROUP_UNEVEN_SPLIT);
    assert_eq!(topo.kv_group_start, 2);
    assert_eq!(topo.kv_group_count, 4);
}

#[test]
fn resolve_topology_rejects_unauthenticated_non_loopback_rendezvous() {
    let cli = TopologyCliArgs {
        tp: Some(2),
        external_workers: true,
        rendezvous: Some("0.0.0.0:29500".to_string()),
        ..Default::default()
    };
    let err = resolve_topology(&cli, None, None, 0, true, false).unwrap_err();
    assert!(
        err.contains("--rendezvous-token"),
        "expected token error, got: {err}"
    );

    let mut authed = cli.clone();
    authed.rendezvous_token = Some("cluster-secret".to_string());
    let resolved = resolve_topology(&authed, None, None, 0, true, false)
        .expect("authenticated non-loopback rendezvous succeeds");
    assert_eq!(resolved.rendezvous_token.as_deref(), Some("cluster-secret"));
}

#[test]
fn build_worker_args_isolates_manifest_and_forwards_token() {
    let topo =
        TopologyConfig::from_dims(2, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 9000)
            .unwrap();
    let addr: SocketAddr = "127.0.0.1:9000".parse().unwrap();

    let no_manifest_spec = WorkerSpawnSpec {
        manifest_path: None,
        core: "mock",
        model: "mock/weights",
        aux_dir: None,
        spill_dir: None,
        core_options_json: None,
        deterministic: false,
        drafter: None,
        spec_mode: SpecMode::Auto,
        max_batch_size: 8,
        max_context_tokens: 1024,
        topology: &topo,
        worker_devices: &[0, 1],
        rendezvous_local_addr: addr,
    };
    let argv = build_worker_args(&no_manifest_spec, 1, 1, "127.0.0.1:9000");
    assert!(argv.windows(2).any(|w| w == ["--drafter", "none"]));
    assert!(argv.iter().any(|a| a == "--no-manifest"));
    assert!(!argv.iter().any(|a| a == "--deterministic"));

    let alt_manifest = Path::new("/opt/alt/subframe.toml");
    let with_manifest_spec = WorkerSpawnSpec {
        manifest_path: Some(alt_manifest),
        deterministic: true,
        drafter: Some("mock"),
        ..no_manifest_spec
    };
    let argv2 =
        build_worker_args_with_token(&with_manifest_spec, 1, 1, "127.0.0.1:9000", Some("tok123"));
    assert!(
        argv2
            .windows(2)
            .any(|w| w == ["--manifest", "/opt/alt/subframe.toml"])
    );
    assert!(!argv2.iter().any(|a| a == "--no-manifest"));
    assert!(argv2.windows(2).any(|w| w == ["--drafter", "mock"]));
    assert!(argv2.iter().any(|a| a == "--deterministic"));
    assert!(
        argv2
            .windows(2)
            .any(|w| w == ["--rendezvous-token", "tok123"])
    );
}

#[test]
fn initial_probe_device_honors_cli_and_manifest_devices_before_fallback() {
    assert_eq!(initial_probe_device(Some(&[2, 3]), Some(&[1, 0]), 0), 2);
    assert_eq!(initial_probe_device(None, Some(&[1, 0]), 0), 1);
    assert_eq!(initial_probe_device(Some(&[]), Some(&[1, 0]), 3), 3);
    assert_eq!(initial_probe_device(None, None, 3), 3);
}

#[test]
fn mtp_mode_forwards_drafter_to_aux_dir_when_aux_dir_unset() {
    let cli = parse_args(&s(&[
        "--core",
        "mock",
        "--spec-mode",
        "mtp",
        "--drafter",
        "/opt/aux-mtp",
    ]))
    .expect("parse mtp drafter")
    .expect("args");
    let resolved = resolve_serve_config(&cli, None, None).expect("resolve");
    assert_eq!(resolved.spec_mode, SpecMode::Mtp);
    assert_eq!(resolved.aux_dir.as_deref(), Some("/opt/aux-mtp"));
    assert!(build_drafter_config(resolved.spec_mode, resolved.drafter_spec.as_deref()).is_none());

    // Explicit --aux-dir wins over --drafter under --spec-mode mtp.
    let cli_explicit = parse_args(&s(&[
        "--core",
        "mock",
        "--spec-mode",
        "mtp",
        "--aux-dir",
        "/opt/explicit-aux",
        "--drafter",
        "/opt/aux-mtp",
    ]))
    .expect("parse explicit aux")
    .expect("args");
    let resolved_explicit = resolve_serve_config(&cli_explicit, None, None).expect("resolve");
    assert_eq!(
        resolved_explicit.aux_dir.as_deref(),
        Some("/opt/explicit-aux")
    );

    // Sentinel `--drafter mock` is never forwarded into aux_dir under `--spec-mode mtp`.
    let cli_mock = parse_args(&s(&[
        "--core",
        "mock",
        "--spec-mode",
        "mtp",
        "--drafter",
        "mock",
    ]))
    .expect("parse mtp mock drafter")
    .expect("args");
    let resolved_mock = resolve_serve_config(&cli_mock, None, None).expect("resolve");
    assert_eq!(resolved_mock.spec_mode, SpecMode::Mtp);
    assert_eq!(resolved_mock.aux_dir, None);

    // Non-MTP mode does NOT forward --drafter into aux_dir.
    let cli_draft = parse_args(&s(&[
        "--core",
        "mock",
        "--spec-mode",
        "draft",
        "--drafter",
        "/opt/ext-drafter",
    ]))
    .expect("parse draft")
    .expect("args");
    let resolved_draft = resolve_serve_config(&cli_draft, None, None).expect("resolve");
    assert_eq!(resolved_draft.aux_dir, None);
    assert_eq!(
        resolved_draft.drafter_spec.as_deref(),
        Some("/opt/ext-drafter")
    );
}

#[test]
fn prefill_chunk_cold_cli_flag_overrides_profile_and_rejects_zero() {
    let prof = HardwareProfile::parse(
        r#"
            [scheduler]
            prefill_chunk_cold = 4096
            "#,
    )
    .unwrap();
    let from_prof = resolve_serve_config(&ServeArgs::default(), None, Some(&prof)).unwrap();
    assert_eq!(from_prof.prefill_chunk_cold, 4096);

    let cli = parse_args(&s(&["--prefill-chunk-cold", "2048"]))
        .expect("parse prefill-chunk-cold")
        .expect("args");
    let overridden = resolve_serve_config(&cli, None, Some(&prof)).unwrap();
    assert_eq!(overridden.prefill_chunk_cold, 2048);

    let zero_cli = parse_args(&s(&["--prefill-chunk-cold", "0"]))
        .expect("parse 0")
        .expect("args");
    let err = resolve_serve_config(&zero_cli, None, None).unwrap_err();
    assert!(err.contains("--prefill-chunk-cold must be >= 1"), "{err}");
}

#[test]
fn parses_reasoning_delimiter_flags_manifest_precedence_and_burst_coalesce_ms() {
    // 1. CLI --reasoning-open / --reasoning-close preserve exact whitespace and commas.
    let cli = parse_args(&s(&[
        "--reasoning-open",
        " <|channel|>thought,v1\n",
        "--reasoning-close",
        "<|end|> ",
        "--burst-coalesce-ms",
        "7",
    ]))
    .expect("parse reasoning delimiters")
    .expect("args");
    let resolved = resolve_serve_config(&cli, None, None).expect("resolve cli");
    assert_eq!(
        resolved.think_tags,
        Some(Some(ThinkTags::new(" <|channel|>thought,v1\n", "<|end|> ")))
    );
    assert_eq!(resolved.burst_coalesce_ms, 7);

    // 2. Manifest [serve] reasoning delimiters and burst_coalesce_ms apply when CLI unset.
    let manifest = Manifest::parse_with_base(
        r#"
            [serve]
            reasoning_open = "<|thought|>"
            reasoning_close = "<|final|>"
            burst_coalesce_ms = 2
            "#,
        Path::new("."),
    )
    .expect("parse manifest");
    let from_manifest =
        resolve_serve_config(&ServeArgs::default(), Some(&manifest), None).expect("resolve");
    assert_eq!(
        from_manifest.think_tags,
        Some(Some(ThinkTags::new("<|thought|>", "<|final|>")))
    );
    assert_eq!(from_manifest.burst_coalesce_ms, 2);

    // 3. CLI `--think-tags none` explicitly overrides manifest reasoning delimiters.
    let cli_disable = parse_args(&s(&["--think-tags", "none", "--burst-coalesce-ms", "0"]))
        .expect("parse disable")
        .expect("args");
    let disabled = resolve_serve_config(&cli_disable, Some(&manifest), None).expect("resolve");
    assert_eq!(disabled.think_tags, Some(None));
    assert_eq!(disabled.burst_coalesce_ms, 0);

    // 4. CLI `--reasoning-open`/`--reasoning-close` wins over manifest.
    let overridden = resolve_serve_config(&cli, Some(&manifest), None).expect("resolve");
    assert_eq!(
        overridden.think_tags,
        Some(Some(ThinkTags::new(" <|channel|>thought,v1\n", "<|end|> ")))
    );
    assert_eq!(overridden.burst_coalesce_ms, 7);

    // 5. Default burst_coalesce_ms when neither CLI nor manifest sets it.
    let default_cfg = resolve_serve_config(&ServeArgs::default(), None, None).expect("default");
    assert_eq!(
        default_cfg.burst_coalesce_ms,
        rk_scheduler::DEFAULT_BURST_COALESCE_MS
    );

    // 6. Validation errors: half-set, empty, and conflict with --think-tags.
    let err = parse_args(&s(&["--reasoning-open", "<|t|>"])).unwrap_err();
    assert!(err.contains("both be specified together"), "{err}");

    let err = parse_args(&s(&["--reasoning-close", "<|/t|>"])).unwrap_err();
    assert!(err.contains("both be specified together"), "{err}");

    let err = parse_args(&s(&["--reasoning-open", "", "--reasoning-close", "</t>"])).unwrap_err();
    assert!(err.contains("non-empty"), "{err}");

    let err = parse_args(&s(&[
        "--think-tags",
        "<think>,</think>",
        "--reasoning-open",
        "<|t|>",
        "--reasoning-close",
        "<|/t|>",
    ]))
    .unwrap_err();
    assert!(err.contains("cannot combine --think-tags"), "{err}");
}

#[test]
fn serve_parity_flags_and_manifest_precedence_for_prefix_cache_chunks_dp_and_devices() {
    let manifest = Manifest::parse_with_base(
        r#"
            [topology]
            tp_size = 2
            world_size = 2
            comm_transport = "pcie_p2p"
            devices = [2, 3]
            [serve]
            enable_prefix_cache = false
            prefill_chunk_cold = 4096
            prefill_chunk_mixed = 512
            allow_teacher_force = true
            "#,
        Path::new("."),
    )
    .expect("parse manifest");

    let from_m = resolve_serve_config(&ServeArgs::default(), Some(&manifest), None).unwrap();
    assert!(!from_m.enable_prefix_cache);
    assert_eq!(from_m.prefill_chunk_cold, 4096);
    assert_eq!(from_m.prefill_chunk_mixed, 512);
    assert_eq!(from_m.allow_teacher_force, Some(true));
    assert_eq!(from_m.dp, 1);

    let topo = resolve_topology(
        &TopologyCliArgs::default(),
        Some(&manifest),
        None,
        0,
        false,
        false,
    )
    .expect("resolve manifest devices");
    assert_eq!(topo.device_for_rank, 2);
    assert_eq!(topo.worker_devices, vec![2, 3]);

    let cli = parse_args(&s(&[
        "--no-prefix-cache",
        "--prefill-chunk-mixed",
        "256",
        "--dp",
        "2",
    ]))
    .unwrap()
    .unwrap();
    let over = resolve_serve_config(&cli, None, None).unwrap();
    assert!(!over.enable_prefix_cache);
    assert_eq!(over.prefill_chunk_mixed, 256);
    assert_eq!(over.dp, 2);

    let zero_dp = parse_args(&s(&["--dp", "0"])).unwrap().unwrap();
    assert!(resolve_serve_config(&zero_dp, None, None).is_err());

    let zero_mixed = parse_args(&s(&["--prefill-chunk-mixed", "0"]))
        .unwrap()
        .unwrap();
    assert!(resolve_serve_config(&zero_mixed, None, None).is_err());
}
