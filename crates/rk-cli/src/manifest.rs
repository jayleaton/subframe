//! Zero-dependency `lmframe.toml` project manifest loader and auto-discovery.

use rk_scheduler::SpecMode;
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) const MANIFEST_FILENAME: &str = "lmframe.toml";

/// Parsed `lmframe.toml` manifest with paths resolved relative to the manifest directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Manifest {
    pub project_name: Option<String>,
    pub language: Option<String>,
    pub backend: Option<String>,
    pub core_library: Option<String>,
    pub model: Option<String>,
    pub model_name: Option<String>,
    pub profile: Option<String>,
    pub device: Option<u32>,
    pub drafter: Option<String>,
    pub spec_mode: Option<SpecMode>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub max_batch_size: Option<usize>,
    pub max_context_tokens: Option<usize>,
    pub allow_reload: Option<bool>,
}

impl Manifest {
    /// Discover `lmframe.toml`: load `explicit` if given, else `./lmframe.toml` if it exists.
    pub(crate) fn discover(explicit: Option<&str>) -> Result<Option<(PathBuf, Self)>, String> {
        match explicit {
            Some(path_str) => {
                let path = PathBuf::from(path_str);
                let manifest = Self::load(&path)?;
                Ok(Some((path, manifest)))
            }
            None => {
                let candidate = PathBuf::from(MANIFEST_FILENAME);
                if candidate.is_file() {
                    let manifest = Self::load(&candidate)?;
                    Ok(Some((candidate, manifest)))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Read and parse an `lmframe.toml` file from disk, resolving relative paths against its parent dir.
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| {
            format!(
                "failed to read manifest `{}`: {e}\n  fix: create one with `lmf new <name>` or pass explicit `--core <path|mock>`",
                path.display()
            )
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        Self::parse_with_base(&text, base_dir)
            .map_err(|e| format!("invalid manifest `{}`: {e}", path.display()))
    }

    /// Parse `lmframe.toml` text and resolve relative paths against `base_dir`.
    pub(crate) fn parse_with_base(text: &str, base_dir: &Path) -> Result<Self, String> {
        let mut m = Self::default();
        let mut section = String::new();

        for (idx, raw_line) in text.lines().enumerate() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_ascii_lowercase();
                if !matches!(section.as_str(), "project" | "core" | "serve") {
                    return Err(format!(
                        "line {}: unknown section `[{section}]` (allowed: [project], [core], [serve])",
                        idx + 1
                    ));
                }
                continue;
            }
            let Some((raw_key, raw_val)) = line.split_once('=') else {
                return Err(format!("line {}: expected `key = value`", idx + 1));
            };
            let key = raw_key.trim();
            let val = raw_val.trim();
            let line_no = idx + 1;

            match (section.as_str(), key) {
                ("project", "name") => m.project_name = Some(parse_string(val, line_no)?),
                ("project", "language") => m.language = Some(parse_string(val, line_no)?),
                ("project", "backend") => m.backend = Some(parse_string(val, line_no)?),
                ("core", "library") => {
                    let s = parse_string(val, line_no)?;
                    if s.trim().is_empty() {
                        return Err(format!("line {line_no}: [core].library must not be empty"));
                    }
                    m.core_library = Some(resolve_special_path(&s, base_dir, &["mock"]));
                }
                ("core", "model") => {
                    let s = parse_string(val, line_no)?;
                    if s.trim().is_empty() {
                        return Err(format!("line {line_no}: [core].model must not be empty"));
                    }
                    m.model = Some(resolve_special_path(
                        &s,
                        base_dir,
                        &["mock", "mock/weights"],
                    ));
                }
                ("core", "model_name") => m.model_name = Some(parse_string(val, line_no)?),
                ("core", "profile") => {
                    let s = parse_string(val, line_no)?;
                    if !s.is_empty() {
                        m.profile = Some(resolve_special_path(&s, base_dir, &[]));
                    }
                }
                ("core", "device") => m.device = Some(parse_u32(val, line_no)?),
                ("core", "drafter") => {
                    let s = parse_string(val, line_no)?;
                    m.drafter = Some(resolve_special_path(&s, base_dir, &["mock", "none", ""]));
                }
                ("core", "spec_mode") => {
                    let s = parse_string(val, line_no)?;
                    m.spec_mode =
                        Some(SpecMode::parse(&s).map_err(|e| format!("line {line_no}: {e}"))?);
                }
                ("serve", "host") => m.host = Some(parse_string(val, line_no)?),
                ("serve", "port") => m.port = Some(parse_u16(val, line_no)?),
                ("serve", "max_batch_size") => m.max_batch_size = Some(parse_usize(val, line_no)?),
                ("serve", "max_context_tokens") => {
                    m.max_context_tokens = Some(parse_usize(val, line_no)?);
                }
                ("serve", "allow_reload") => m.allow_reload = Some(parse_bool(val, line_no)?),
                ("", _) => {
                    return Err(format!(
                        "line {line_no}: key `{key}` must appear under a section ([project], [core], or [serve])"
                    ));
                }
                (sec, _) => {
                    return Err(format!(
                        "line {line_no}: unknown key `{key}` in section `[{sec}]`"
                    ));
                }
            }
        }
        Ok(m)
    }

    /// Suggested build command for actionable missing-library errors.
    #[must_use]
    pub(crate) fn build_hint(&self) -> &'static str {
        match self.language.as_deref() {
            Some("rust") => "cargo build",
            Some("zig") => "zig build",
            Some("c" | "cpp") => "make",
            _ => "make / cargo build / zig build",
        }
    }
}

fn resolve_special_path(raw: &str, base_dir: &Path, keep_literal: &[&str]) -> String {
    if keep_literal.iter().any(|k| raw.eq_ignore_ascii_case(k)) {
        return raw.to_string();
    }
    let p = Path::new(raw);
    if p.is_absolute() || base_dir.as_os_str().is_empty() || base_dir == Path::new(".") {
        raw.to_string()
    } else {
        base_dir.join(p).display().to_string()
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_double {
            escaped = true;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '#' && !in_double && !in_single {
            return &line[..idx];
        }
    }
    line
}

fn parse_string(val: &str, line_no: usize) -> Result<String, String> {
    if val.len() >= 2 && val.starts_with('\'') && val.ends_with('\'') {
        let inner = &val[1..val.len() - 1];
        if inner.contains('\'') {
            return Err(format!(
                "line {line_no}: unexpected `'` inside single-quoted string"
            ));
        }
        return Ok(inner.to_string());
    }
    if val.len() >= 2 && val.starts_with('"') && val.ends_with('"') {
        let inner = &val[1..val.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                let esc = chars.next().ok_or_else(|| {
                    format!("line {line_no}: trailing backslash in quoted string")
                })?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => {
                        return Err(format!(
                            "line {line_no}: unsupported escape sequence `\\{other}`"
                        ));
                    }
                }
            } else if ch == '"' {
                return Err(format!(
                    "line {line_no}: unescaped `\"` inside quoted string"
                ));
            } else {
                out.push(ch);
            }
        }
        return Ok(out);
    }
    Err(format!(
        "line {line_no}: expected quoted string, got `{val}`"
    ))
}

fn parse_u32(val: &str, line_no: usize) -> Result<u32, String> {
    val.replace('_', "")
        .parse::<u32>()
        .map_err(|_| format!("line {line_no}: invalid u32 `{val}`"))
}

fn parse_u16(val: &str, line_no: usize) -> Result<u16, String> {
    val.replace('_', "")
        .parse::<u16>()
        .map_err(|_| format!("line {line_no}: invalid port `{val}`"))
}

fn parse_usize(val: &str, line_no: usize) -> Result<usize, String> {
    val.replace('_', "")
        .parse::<usize>()
        .map_err(|_| format!("line {line_no}: invalid integer `{val}`"))
}

fn parse_bool(val: &str, line_no: usize) -> Result<bool, String> {
    match val {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(format!("line {line_no}: invalid bool `{other}`")),
    }
}

#[cfg(test)]
mod tests {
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

        let err =
            Manifest::parse_with_base("[unknown]\nfoo = \"bar\"\n", Path::new(".")).unwrap_err();
        assert!(err.contains("unknown section"));

        let err =
            Manifest::parse_with_base("[core]\nbogus_key = \"x\"\n", Path::new(".")).unwrap_err();
        assert!(err.contains("unknown key `bogus_key`"));

        let err =
            Manifest::parse_with_base("[core]\nlibrary = \"\"\n", Path::new(".")).unwrap_err();
        assert!(err.contains("[core].library must not be empty"));

        let err =
            Manifest::parse_with_base("[core]\nmodel = \"  \"\n", Path::new(".")).unwrap_err();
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
}
