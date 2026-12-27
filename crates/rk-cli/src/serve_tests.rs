use super::*;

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
