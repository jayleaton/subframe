use super::*;

#[test]
fn parses_manifest_and_resolves_relative_paths() {
    let toml = r#"
        [project]
        name = "demo-core"
        language = "zig"
        backend = "cpu"

        [core]
        library = "zig-out/lib/libdemo_core.so"
        model = "mock/weights"
        model_name = "demo-served"
        device = 0
        spec_mode = "off"
        drafter = "none"

        [serve]
        host = "127.0.0.1"
        port = 9091
        max_batch_size = 8
        max_context_tokens = 16_384
        allow_reload = true
    "#;
    let m = Manifest::parse_with_base(toml, Path::new("projects/demo")).unwrap();
    assert_eq!(m.project_name.as_deref(), Some("demo-core"));
    assert_eq!(m.language.as_deref(), Some("zig"));
    assert_eq!(
        m.core_library.as_deref(),
        Some("projects/demo/zig-out/lib/libdemo_core.so")
    );
    assert_eq!(m.model.as_deref(), Some("mock/weights"));
    assert_eq!(m.model_name.as_deref(), Some("demo-served"));
    assert_eq!(m.spec_mode, Some(SpecMode::Off));
    assert_eq!(m.drafter.as_deref(), Some("none"));
    assert_eq!(m.port, Some(9091));
    assert_eq!(m.max_batch_size, Some(8));
    assert_eq!(m.max_context_tokens, Some(16_384));
    assert_eq!(m.allow_reload, Some(true));
    assert_eq!(m.build_hint(), "zig build");
}

#[test]
fn rejects_malformed_manifest_lines() {
    let err = Manifest::parse_with_base("[serve]\nport = nope\n", Path::new(".")).unwrap_err();
    assert!(err.contains("line 2"));

    let err = Manifest::parse_with_base("[unknown]\nfoo = \"bar\"\n", Path::new(".")).unwrap_err();
    assert!(err.contains("unknown section"));

    let err = Manifest::parse_with_base("[core]\nbogus_key = \"x\"\n", Path::new(".")).unwrap_err();
    assert!(err.contains("unknown key `bogus_key`"));

    let err = Manifest::parse_with_base("[core]\nlibrary = \"\"\n", Path::new(".")).unwrap_err();
    assert!(err.contains("[core].library must not be empty"));

    let err = Manifest::parse_with_base("[core]\nmodel = \"  \"\n", Path::new(".")).unwrap_err();
    assert!(err.contains("[core].model must not be empty"));
}

#[test]
fn parses_single_quoted_and_escaped_double_quoted_strings() {
    let toml = r#"
        [project]
        name = 'literal#name' # trailing comment
        [core]
        library = "./libdemo.so"
        model_name = "my \"quoted\" \\ model"
    "#;
    let m = Manifest::parse_with_base(toml, Path::new(".")).unwrap();
    assert_eq!(m.project_name.as_deref(), Some("literal#name"));
    assert_eq!(m.core_library.as_deref(), Some("./libdemo.so"));
    assert_eq!(m.model_name.as_deref(), Some("my \"quoted\" \\ model"));
}

#[test]
fn parses_and_validates_topology_and_extended_core_fields() {
    let ok_toml = r#"
        [core]
        library = "mock"
        model = "mock/weights"
        aux_dir = "aux"
        spill_dir = "spill"
        core_options_json = '{"quant":"fp8"}'

        [topology]
        tp_size = 2
        pp_size = 1
        ep_size = 1
        tp_rank = 0
        pp_rank = 0
        ep_rank = 0
        world_size = 2
        global_rank = 0
        comm_transport = "nvlink"
        kv_group_mode = "even_shard"
    "#;
    let m = Manifest::parse_with_base(ok_toml, Path::new("work")).expect("valid topology");
    assert_eq!(m.aux_dir.as_deref(), Some("work/aux"));
    assert_eq!(m.spill_dir.as_deref(), Some("work/spill"));
    assert_eq!(m.core_options_json.as_deref(), Some("{\"quant\":\"fp8\"}"));
    let topo = m.topology.as_ref().expect("topology");
    assert_eq!(topo.tp_size, 2);
    assert_eq!(topo.world_size, 2);

    let bad_toml = r#"
        [topology]
        tp_size = 2
        world_size = 2
        comm_transport = "none"
    "#;
    let err = Manifest::parse_with_base(bad_toml, Path::new(".")).unwrap_err();
    assert!(err.contains("topology.comm_transport"));
}

#[test]
fn resolves_cross_platform_shared_lib_extension_and_tokenizer_field() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("rk_manifest_ext_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libdemo.dylib");
    std::fs::write(&dylib, b"").expect("create dylib");

    let so_path = dir.join("libdemo.so");
    assert_eq!(
        resolve_shared_lib_ext(&so_path.display().to_string(), ".dylib"),
        dylib.display().to_string()
    );
    assert_eq!(
        resolve_shared_lib_ext(&so_path.display().to_string(), ".so"),
        so_path.display().to_string()
    );

    let m = Manifest::parse_with_base(
        "[core]\nlibrary = \"mock\"\ntokenizer = \"tok-dir\"\n",
        &dir,
    )
    .expect("parse tokenizer field");
    assert_eq!(
        m.tokenizer.as_deref(),
        Some(dir.join("tok-dir").display().to_string().as_str())
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn parses_and_validates_reasoning_delimiters_and_burst_coalesce_ms() {
    let toml = r#"
        [serve]
        reasoning_open = "<|channel|>thought,trace\n"
        reasoning_close = "<|end|> "
        burst_coalesce_ms = 6
    "#;
    let m = Manifest::parse_with_base(toml, Path::new(".")).expect("parse serve extensions");
    assert_eq!(
        m.reasoning_tags(),
        Some(ThinkTags::new("<|channel|>thought,trace\n", "<|end|> "))
    );
    assert_eq!(m.burst_coalesce_ms, Some(6));

    // Zero is explicitly valid and disables idle-wakeup coalescing.
    let m_zero = Manifest::parse_with_base("[serve]\nburst_coalesce_ms = 0\n", Path::new("."))
        .expect("parse zero burst_coalesce_ms");
    assert_eq!(m_zero.burst_coalesce_ms, Some(0));

    // Half-specified delimiters must be rejected.
    let err = Manifest::parse_with_base(
        "[serve]\nreasoning_open = \"<|thought|>\"\n",
        Path::new("."),
    )
    .unwrap_err();
    assert!(
        err.contains("reasoning_open") && err.contains("reasoning_close"),
        "{err}"
    );

    let err = Manifest::parse_with_base("[serve]\nreasoning_close = \"<|end|>\"\n", Path::new("."))
        .unwrap_err();
    assert!(
        err.contains("reasoning_open") && err.contains("reasoning_close"),
        "{err}"
    );

    // Empty delimiter strings must be rejected.
    let err = Manifest::parse_with_base(
        "[serve]\nreasoning_open = \"\"\nreasoning_close = \"</r>\"\n",
        Path::new("."),
    )
    .unwrap_err();
    assert!(
        err.contains("[serve].reasoning_open must not be empty"),
        "{err}"
    );

    let err = Manifest::parse_with_base(
        "[serve]\nreasoning_open = \"<r>\"\nreasoning_close = \"\"\n",
        Path::new("."),
    )
    .unwrap_err();
    assert!(
        err.contains("[serve].reasoning_close must not be empty"),
        "{err}"
    );
}

#[test]
fn parses_topology_devices_and_serve_parity_fields() {
    let toml = r#"
        [topology]
        tp_size = 2
        world_size = 2
        comm_transport = "pcie_p2p"
        devices = [1, 3]

        [serve]
        enable_prefix_cache = false
        prefill_chunk_cold = 4096
        prefill_chunk_mixed = 512
        allow_teacher_force = true
    "#;
    let m = Manifest::parse_with_base(toml, Path::new(".")).expect("parse parity fields");
    assert_eq!(m.topology_devices, Some(vec![1, 3]));
    assert_eq!(m.enable_prefix_cache, Some(false));
    assert_eq!(m.prefill_chunk_cold, Some(4096));
    assert_eq!(m.prefill_chunk_mixed, Some(512));
    assert_eq!(m.allow_teacher_force, Some(true));

    let err = Manifest::parse_with_base("[topology]\ndevices = []\n", Path::new(".")).unwrap_err();
    assert!(err.contains("at least one device"), "{err}");

    let err = Manifest::parse_with_base("[serve]\nprefill_chunk_mixed = 0\n", Path::new("."))
        .unwrap_err();
    assert!(err.contains("prefill_chunk_mixed must be >= 1"), "{err}");
}
