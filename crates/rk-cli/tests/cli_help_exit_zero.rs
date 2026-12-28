//! Integration tests verifying `subframe <subcommand> --help` / `-h` exit 0 on the real binary.

use std::process::Command;

#[test]
fn all_subcommands_help_flags_exit_zero_to_stdout() {
    let bin = env!("CARGO_BIN_EXE_subframe");
    let subcommands = [
        "new",
        "check-abi",
        "serve",
        "worker",
        "bench",
        "bench-decode",
        "kl-eval",
        "capabilities",
        "inspect",
        "gate",
        "info",
    ];
    for sub in subcommands {
        for flag in ["-h", "--help"] {
            let output = Command::new(bin)
                .args([sub, flag])
                .output()
                .unwrap_or_else(|e| panic!("failed to run `subframe {sub} {flag}`: {e}"));
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                output.status.code(),
                Some(0),
                "`subframe {sub} {flag}` exited {:?}; stderr={stderr}",
                output.status.code()
            );
            assert!(
                stdout.contains(&format!("Usage: subframe {sub}")),
                "`subframe {sub} {flag}` stdout missing Usage header:\n{stdout}"
            );
            assert!(
                stderr.is_empty(),
                "`subframe {sub} {flag}` wrote to stderr:\n{stderr}"
            );
        }
    }
}
