//! `subframe gate` subcommand: thin wrapper invoking `python3 -m recipe_testkit gate`.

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

    // 2. Check ancestors of the `subframe` binary (e.g. `<repo>/target/debug/subframe`).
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

fn missing_testkit_error(explicit: Option<&str>) -> String {
    match explicit {
        Some(dir) => format!(
            "`recipe_testkit` is not importable from `--testkit-dir {dir}`\n  \
             fix: pass `--testkit-dir <path/to/testkit/src>` pointing at the directory containing `recipe_testkit`"
        ),
        None => "`recipe_testkit` is not importable by `python3` (running out-of-tree)\n  \
             fix: pass `--testkit-dir <path/to/testkit/src>` or set `PYTHONPATH=<path/to/testkit/src>`"
            .to_string(),
    }
}

fn recipe_testkit_importable(pythonpath: Option<&str>) -> bool {
    let mut probe = Command::new("python3");
    probe.args(["-c", "import recipe_testkit"]);
    if let Some(pp) = pythonpath {
        probe.env("PYTHONPATH", pp);
    }
    probe
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

pub(crate) fn cmd_gate(args: &[String]) -> Result<String, String> {
    run_testkit_subcommand("gate", help::gate_wrapper_header(), args)
}

pub(crate) fn cmd_bench(args: &[String]) -> Result<String, String> {
    run_testkit_subcommand("bench", help::bench_wrapper_header(), args)
}

fn run_testkit_subcommand(
    subcommand: &str,
    help_header: String,
    args: &[String],
) -> Result<String, String> {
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

    let located = locate_testkit_src(testkit_dir.as_deref());
    let pythonpath = located.as_deref().map(build_pythonpath);

    let mut cmd = Command::new("python3");
    cmd.arg("-m").arg("recipe_testkit").arg(subcommand);
    cmd.args(&forward);

    if let Some(pp) = &pythonpath {
        cmd.env("PYTHONPATH", pp);
    }

    let wants_help = forward.iter().any(|a| a == "-h" || a == "--help");
    if wants_help {
        let output = cmd.output().map_err(|e| {
            format!(
                "failed to invoke `python3 -m recipe_testkit {subcommand}`: {e}\n  \
                 fix: ensure Python 3.11+ is on PATH and either install `recipe_testkit` or pass `--testkit-dir <path/to/testkit/src>`"
            )
        })?;
        if output.status.success() {
            let body = String::from_utf8_lossy(&output.stdout);
            return Ok(format!("{help_header}\n\n{}", body.trim_end()));
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named") && stderr.contains("recipe_testkit") {
            return Err(missing_testkit_error(testkit_dir.as_deref()));
        }
        let code = output.status.code().unwrap_or(1);
        return Err(format!(
            "`recipe_testkit {subcommand}` exited with status {code}"
        ));
    }

    let status = cmd.status().map_err(|e| {
        format!(
            "failed to invoke `python3 -m recipe_testkit {subcommand}`: {e}\n  \
             fix: ensure Python 3.11+ is on PATH and either install `recipe_testkit` or pass `--testkit-dir <path/to/testkit/src>`"
        )
    })?;

    if status.success() {
        Ok(String::new())
    } else {
        if !recipe_testkit_importable(pythonpath.as_deref()) {
            return Err(missing_testkit_error(testkit_dir.as_deref()));
        }
        let code = status.code().unwrap_or(1);
        Err(format!(
            "`recipe_testkit {subcommand}` exited with status {code}"
        ))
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
        assert!(out.is_ok(), "subframe gate --mock --quick failed: {out:?}");

        let bench_ok = cmd_bench(&["--mock".to_string()]);
        assert!(
            bench_ok.is_ok(),
            "subframe bench --mock failed: {bench_ok:?}"
        );

        let bench_rejected = cmd_bench(&["--benchmark".to_string(), "custom".to_string()]);
        assert!(
            bench_rejected.is_err(),
            "subframe bench should reject unapproved custom benchmark"
        );
    }

    #[test]
    fn surfaces_testkit_dir_hint_when_recipe_testkit_not_importable() {
        let err = cmd_gate(&[
            "--testkit-dir".to_string(),
            "/nonexistent/testkit/src".to_string(),
            "--help".to_string(),
        ])
        .unwrap_err();
        assert!(
            err.contains("--testkit-dir <path/to/testkit/src>"),
            "expected --testkit-dir hint, got: {err}"
        );
        let msg = missing_testkit_error(None);
        assert!(msg.contains("--testkit-dir <path/to/testkit/src>"));
    }
}
