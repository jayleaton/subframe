//! `subframe new` subcommand: scaffold first-class C, C++, Rust, and Zig model core projects.

use crate::{help, next_arg};
use std::fs;
use std::path::{Path, PathBuf};

const SUBFRAME_CORE_H: &str = include_str!("../../../include/subframe_core.h");

const TPL_C_MAKEFILE: &str = include_str!("../../../templates/c/Makefile");
const TPL_C_SRC: &str = include_str!("../../../templates/c/src/core.c");
const TPL_C_README: &str = include_str!("../../../templates/c/README.md");

const TPL_CPP_MAKEFILE: &str = include_str!("../../../templates/cpp/Makefile");
const TPL_CPP_SRC: &str = include_str!("../../../templates/cpp/src/core.cpp");
const TPL_CPP_README: &str = include_str!("../../../templates/cpp/README.md");

const TPL_RUST_CARGO: &str = include_str!("../../../templates/rust/Cargo.toml");
const TPL_RUST_ABI: &str = include_str!("../../../templates/rust/src/abi.rs");
const TPL_RUST_SRC: &str = include_str!("../../../templates/rust/src/lib.rs");
const TPL_RUST_README: &str = include_str!("../../../templates/rust/README.md");

const TPL_ZIG_BUILD: &str = include_str!("../../../templates/zig/build.zig");
const TPL_ZIG_SRC: &str = include_str!("../../../templates/zig/src/core.zig");
const TPL_ZIG_README: &str = include_str!("../../../templates/zig/README.md");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lang {
    C,
    Cpp,
    Rust,
    Zig,
}

/// Single source of truth for `subframe new` language/backend support and help text.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LangSpec {
    pub(crate) lang: Lang,
    pub(crate) canonical: &'static str,
    pub(crate) aliases: &'static [&'static str],
    pub(crate) backends: &'static [&'static str],
    pub(crate) build_cmd: &'static str,
}

pub(crate) const DEFAULT_LANG: Lang = Lang::Rust;

pub(crate) const ALL_BACKENDS: &[&str] = &["cpu", "cuda", "hip", "metal"];

pub(crate) const LANG_SPECS: &[LangSpec] = &[
    LangSpec {
        lang: Lang::Rust,
        canonical: "rust",
        aliases: &["rust", "rs"],
        backends: ALL_BACKENDS,
        build_cmd: "cargo build",
    },
    LangSpec {
        lang: Lang::C,
        canonical: "c",
        aliases: &["c"],
        backends: &["cpu", "cuda"],
        build_cmd: "make",
    },
    LangSpec {
        lang: Lang::Cpp,
        canonical: "cpp",
        aliases: &["cpp", "c++", "cxx"],
        backends: ALL_BACKENDS,
        build_cmd: "make",
    },
    LangSpec {
        lang: Lang::Zig,
        canonical: "zig",
        aliases: &["zig"],
        backends: ALL_BACKENDS,
        build_cmd: "zig build",
    },
];

pub(crate) fn lang_choices_pipe() -> String {
    LANG_SPECS
        .iter()
        .map(|s| s.canonical)
        .collect::<Vec<_>>()
        .join("|")
}

pub(crate) fn backend_choices_pipe() -> String {
    ALL_BACKENDS.join("|")
}

pub(crate) fn backend_restrictions_note() -> String {
    let notes: Vec<String> = LANG_SPECS
        .iter()
        .filter(|s| s.backends.len() < ALL_BACKENDS.len())
        .map(|s| format!("{} supports {}", s.canonical, s.backends.join("|")))
        .collect();
    if notes.is_empty() {
        String::new()
    } else {
        format!(" ({})", notes.join("; "))
    }
}

impl Lang {
    fn spec(self) -> &'static LangSpec {
        LANG_SPECS
            .iter()
            .find(|s| s.lang == self)
            .expect("all Lang variants listed in LANG_SPECS")
    }

    fn parse(raw: &str) -> Result<Self, String> {
        let lower = raw.to_ascii_lowercase();
        for spec in LANG_SPECS {
            if spec.aliases.contains(&lower.as_str()) {
                return Ok(spec.lang);
            }
        }
        Err(format!(
            "unsupported --lang `{raw}` (expected {})\n  \
             fix: e.g. `subframe new my-core --lang rust` (or omit `--lang` for rust)",
            LANG_SPECS
                .iter()
                .map(|s| s.canonical)
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::Rust => "rust",
            Self::Zig => "zig",
        }
    }

    fn build_cmd(self) -> &'static str {
        self.spec().build_cmd
    }

    fn library_rel_path(self, lib_name: &str) -> String {
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        match self {
            Self::C | Self::Cpp => format!("./lib{lib_name}.{ext}"),
            Self::Rust => format!("target/debug/lib{lib_name}.{ext}"),
            Self::Zig => format!("zig-out/lib/lib{lib_name}.{ext}"),
        }
    }
}

struct NewArgs {
    name: String,
    lang: Lang,
    backend: String,
    dir: Option<PathBuf>,
    force: bool,
}

fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("project name must not be empty".to_string());
    }
    let first = name.as_bytes()[0];
    if !first.is_ascii_alphabetic() {
        return Err(format!(
            "project name `{name}` must start with an ASCII letter\n  \
             fix: use a name like `my-core` or `my_core`"
        ));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!(
            "project name `{name}` may only contain ASCII letters, digits, `-`, and `_`"
        ));
    }
    Ok(())
}

fn validate_backend(lang: Lang, backend: &str) -> Result<String, String> {
    let lower = backend.to_ascii_lowercase();
    let allowed = lang.spec().backends;
    if !allowed.contains(&lower.as_str()) {
        return Err(format!(
            "unsupported --backend `{backend}` for --lang {} (allowed: {})",
            lang.as_str(),
            allowed.join(", ")
        ));
    }
    Ok(lower)
}

fn parse_args(args: &[String]) -> Result<Option<NewArgs>, String> {
    let mut name: Option<String> = None;
    let mut lang = DEFAULT_LANG;
    let mut backend = "cpu".to_string();
    let mut dir: Option<PathBuf> = None;
    let mut force = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lang" | "-l" => lang = Lang::parse(next_arg(args, &mut i, "--lang")?)?,
            "--backend" | "-b" => backend = next_arg(args, &mut i, "--backend")?.to_string(),
            "--dir" | "-o" => dir = Some(PathBuf::from(next_arg(args, &mut i, "--dir")?)),
            "--force" => force = true,
            "--help" | "-h" => return Ok(None),
            arg if arg.starts_with('-') => {
                return Err(format!(
                    "unknown `subframe new` option `{arg}` (run `subframe new --help`)"
                ));
            }
            pos => {
                if name.is_some() {
                    return Err(format!("unexpected extra positional argument `{pos}`"));
                }
                name = Some(pos.to_string());
            }
        }
        i += 1;
    }

    let name = name.ok_or_else(|| {
        format!(
            "missing project name\n  fix: run `subframe new <name>` (default: {}) or pass `--lang <{}>`",
            DEFAULT_LANG.as_str(),
            lang_choices_pipe()
        )
    })?;
    validate_name(&name)?;
    let backend = validate_backend(lang, &backend)?;
    Ok(Some(NewArgs {
        name,
        lang,
        backend,
        dir,
        force,
    }))
}

fn render(template: &str, name: &str, lib_name: &str, backend: &str) -> String {
    template
        .replace("{{NAME}}", name)
        .replace("{{LIB_NAME}}", lib_name)
        .replace("{{BACKEND}}", backend)
}

fn render_manifest(name: &str, lang: Lang, backend: &str, lib_rel: &str) -> String {
    format!(
        "[project]\n\
         name = \"{name}\"\n\
         language = \"{}\"\n\
         backend = \"{backend}\"\n\
         \n\
         [core]\n\
         library = \"{lib_rel}\"\n\
         model = \"mock/weights\"\n\
         device = 0\n\
         spec_mode = \"auto\"\n\
         \n\
         [serve]\n\
         host = \"127.0.0.1\"\n\
         port = 8080\n\
         max_batch_size = 16\n\
         max_context_tokens = 4096\n",
        lang.as_str()
    )
}

fn write_project_file(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory `{}`: {e}", parent.display()))?;
    }
    fs::write(path, content).map_err(|e| format!("failed to write `{}`: {e}", path.display()))
}

pub(crate) fn cmd_new(args: &[String]) -> Result<String, String> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(help::new_help());
    };
    let target_dir = cfg.dir.unwrap_or_else(|| PathBuf::from(&cfg.name));
    if target_dir.exists() && !cfg.force {
        return Err(format!(
            "target directory `{}` already exists\n  \
             fix: pass `--force` to overwrite or choose another path with `--dir <path>`",
            target_dir.display()
        ));
    }

    let lib_name = cfg.name.replace('-', "_");
    let lib_rel = cfg.lang.library_rel_path(&lib_name);

    write_project_file(&target_dir.join("include/subframe_core.h"), SUBFRAME_CORE_H)?;
    write_project_file(
        &target_dir.join("subframe.toml"),
        &render_manifest(&cfg.name, cfg.lang, &cfg.backend, &lib_rel),
    )?;

    match cfg.lang {
        Lang::C => {
            write_project_file(
                &target_dir.join("Makefile"),
                &render(TPL_C_MAKEFILE, &cfg.name, &lib_name, &cfg.backend),
            )?;
            write_project_file(
                &target_dir.join("src/core.c"),
                &render(TPL_C_SRC, &cfg.name, &lib_name, &cfg.backend),
            )?;
            write_project_file(
                &target_dir.join("README.md"),
                &render(TPL_C_README, &cfg.name, &lib_name, &cfg.backend),
            )?;
        }
        Lang::Cpp => {
            write_project_file(
                &target_dir.join("Makefile"),
                &render(TPL_CPP_MAKEFILE, &cfg.name, &lib_name, &cfg.backend),
            )?;
            write_project_file(
                &target_dir.join("src/core.cpp"),
                &render(TPL_CPP_SRC, &cfg.name, &lib_name, &cfg.backend),
            )?;
            write_project_file(
                &target_dir.join("README.md"),
                &render(TPL_CPP_README, &cfg.name, &lib_name, &cfg.backend),
            )?;
        }
        Lang::Rust => {
            write_project_file(
                &target_dir.join("Cargo.toml"),
                &render(TPL_RUST_CARGO, &cfg.name, &lib_name, &cfg.backend),
            )?;
            write_project_file(
                &target_dir.join("src/abi.rs"),
                &render(TPL_RUST_ABI, &cfg.name, &lib_name, &cfg.backend),
            )?;
            write_project_file(
                &target_dir.join("src/lib.rs"),
                &render(TPL_RUST_SRC, &cfg.name, &lib_name, &cfg.backend),
            )?;
            write_project_file(
                &target_dir.join("README.md"),
                &render(TPL_RUST_README, &cfg.name, &lib_name, &cfg.backend),
            )?;
        }
        Lang::Zig => {
            write_project_file(
                &target_dir.join("build.zig"),
                &render(TPL_ZIG_BUILD, &cfg.name, &lib_name, &cfg.backend),
            )?;
            write_project_file(
                &target_dir.join("src/core.zig"),
                &render(TPL_ZIG_SRC, &cfg.name, &lib_name, &cfg.backend),
            )?;
            write_project_file(
                &target_dir.join("README.md"),
                &render(TPL_ZIG_README, &cfg.name, &lib_name, &cfg.backend),
            )?;
        }
    }

    Ok(format!(
        "created SubFrame {} core `{}` at {}\n  \
         next:\n    \
         cd {}\n    \
         {}\n    \
         subframe check-abi\n    \
         subframe serve",
        cfg.lang.as_str(),
        cfg.name,
        target_dir.display(),
        target_dir.display(),
        cfg.lang.build_cmd()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_root(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()))
    }

    #[test]
    fn scaffolds_all_four_languages_and_refuses_overwrite_without_force() {
        let root = tmp_root("sf_new_test");
        for (lang, backend, expected_file) in [
            ("c", "cuda", "src/core.c"),
            ("cpp", "hip", "src/core.cpp"),
            ("rust", "cpu", "src/lib.rs"),
            ("zig", "cpu", "src/core.zig"),
        ] {
            let dir = root.join(format!("{lang}-proj"));
            let args = vec![
                format!("{lang}-demo"),
                "--lang".to_string(),
                lang.to_string(),
                "--backend".to_string(),
                backend.to_string(),
                "--dir".to_string(),
                dir.display().to_string(),
            ];
            let out = cmd_new(&args).expect("scaffold succeeds");
            assert!(out.contains("subframe check-abi"));
            assert!(dir.join("subframe.toml").is_file());
            assert!(dir.join("include/subframe_core.h").is_file());
            assert!(dir.join(expected_file).is_file());
            if matches!(lang, "c" | "cpp") {
                let manifest = fs::read_to_string(dir.join("subframe.toml")).unwrap();
                assert!(
                    manifest.contains("library = \"./lib"),
                    "expected ./lib prefix in C/C++ manifest, got:\n{manifest}"
                );
            }

            // Second run without --force fails with actionable hint.
            let err = cmd_new(&args).unwrap_err();
            assert!(err.contains("--force"));
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn default_lang_is_rust_without_flag() {
        let root = tmp_root("sf_new_default_rust");
        let dir = root.join("my-core");
        let args = vec![
            "my-core".to_string(),
            "--dir".to_string(),
            dir.display().to_string(),
        ];
        let out = cmd_new(&args).expect("default scaffold succeeds");
        assert!(out.contains("created SubFrame rust core `my-core`"));
        assert!(out.contains("cargo build"));
        assert!(dir.join("Cargo.toml").is_file());
        assert!(dir.join("src/lib.rs").is_file());
        assert!(dir.join("src/abi.rs").is_file());
        let manifest = fs::read_to_string(dir.join("subframe.toml")).unwrap();
        assert!(manifest.contains("language = \"rust\""));
        assert!(manifest.contains("backend = \"cpu\""));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lang_specs_table_matches_help_and_backend_validation() {
        let help_text = help::new_help();
        assert!(help_text.contains(&format!("--lang <{}>", lang_choices_pipe())));
        assert!(help_text.contains(&format!("(default: {})", DEFAULT_LANG.as_str())));
        assert!(help_text.contains(&format!("--backend <{}>", backend_choices_pipe())));
        for spec in LANG_SPECS {
            for &alias in spec.aliases {
                assert_eq!(Lang::parse(alias).unwrap(), spec.lang);
            }
            for &b in ALL_BACKENDS {
                let res = validate_backend(spec.lang, b);
                assert_eq!(res.is_ok(), spec.backends.contains(&b));
            }
        }
    }
}
