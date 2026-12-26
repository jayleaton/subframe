//! `lmf gate` subcommand: thin wrapper invoking `python3 -m recipe_testkit gate`.

use crate::{help, next_arg};
use std::path::{Path, PathBuf};
use std::process::Command;

fn locate_testkit_src(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        let p = PathBuf::from(dir);
        if p.join("recipe_testkit").is_dir() {
            return Some(p);
        }
        if p.join("src/recipe_testkit").is_dir() {
            return Some(p.join("src"));
        }
        return Some(p);
    }

    // 1. Check `./testkit/src` relative to current working directory and its ancestors.
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join("testkit/src");
            if candidate.join("recipe_testkit").is_dir() {
                return Some(candidate);
            }
        }
    }

    // 2. Check ancestors of the `lmf` binary (e.g. `<repo>/target/debug/lmf`).
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join("testkit/src");
            if candidate.join("recipe_testkit").is_dir() {
                return Some(candidate);
            }
        }
    }
    None
}

fn build_pythonpath(extra: &Path) -> String {
    match std::env::var("PYTHONPATH") {
        Ok(existing) if !existing.is_empty() => format!("{}:{existing}", extra.display()),
        _ => extra.display().to_string(),
    }
}

pub(crate) fn cmd_gate(args: &[String]) -> Result<String, String> {
    let mut testkit_dir: Option<String> = None;
    let mut forward: Vec<String> = Vec::with_capacity(args.len());

    let mut i = 0;
    while i < args.len() {
        if args[i] == "--testkit-dir" {
            testkit_dir = Some(next_arg(args, &mut i, "--testkit-dir")?.to_string());
        } else {
            forward.push(args[i].clone());
        }
        i += 1;
    }

    let mut cmd = Command::new("python3");
    cmd.arg("-m").arg("recipe_testkit").arg("gate");
    cmd.args(&forward);

    if let Some(src_dir) = locate_testkit_src(testkit_dir.as_deref()) {
        cmd.env("PYTHONPATH", build_pythonpath(&src_dir));
    }

    let wants_help = forward.iter().any(|a| a == "-h" || a == "--help");
    if wants_help {
        let output = cmd.output().map_err(|e| {
            format!(
                "failed to invoke `python3 -m recipe_testkit gate`: {e}\n  \
                 fix: ensure Python 3.11+ is on PATH and either install `recipe_testkit` or pass `--testkit-dir <path/to/testkit/src>`"
            )
        })?;
        if output.status.success() {
            let body = String::from_utf8_lossy(&output.stdout);
            return Ok(format!(
                "{}\n\n{}",
                help::gate_wrapper_header(),
                body.trim_end()
            ));
        }
        let code = output.status.code().unwrap_or(1);
        return Err(format!("`recipe_testkit gate` exited with status {code}"));
    }

    let status = cmd.status().map_err(|e| {
        format!(
            "failed to invoke `python3 -m recipe_testkit gate`: {e}\n  \
             fix: ensure Python 3.11+ is on PATH and either install `recipe_testkit` or pass `--testkit-dir <path/to/testkit/src>`"
        )
    })?;

    if status.success() {
        Ok(String::new())
    } else {
        let code = status.code().unwrap_or(1);
        Err(format!("`recipe_testkit gate` exited with status {code}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locates_workspace_testkit_and_runs_mock_quick_gate() {
        let found = locate_testkit_src(None).expect("workspace testkit/src should be discoverable");
        assert!(found.join("recipe_testkit").is_dir());

        let out = cmd_gate(&["--mock".to_string(), "--quick".to_string()]);
        assert!(out.is_ok(), "lmf gate --mock --quick failed: {out:?}");
    }
}
