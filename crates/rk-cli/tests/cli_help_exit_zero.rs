//! Integration tests verifying `lmf <subcommand> --help` / `-h` exit 0 on the real binary.

use std::process::Command;

#[test]
fn all_nine_subcommands_help_flags_exit_zero_to_stdout() {
    let bin = env!("CARGO_BIN_EXE_lmf");
    let subcommands = [
        "new",
        "check-abi",
        "serve",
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
                .unwrap_or_else(|e| panic!("failed to run `lmf {sub} {flag}`: {e}"));
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                output.status.code(),
                Some(0),
                "`lmf {sub} {flag}` exited {:?}; stderr={stderr}",
                output.status.code()
            );
            assert!(
                stdout.contains(&format!("Usage: lmf {sub}")),
                "`lmf {sub} {flag}` stdout missing Usage header:\n{stdout}"
            );
            assert!(
                stderr.is_empty(),
                "`lmf {sub} {flag}` wrote to stderr:\n{stderr}"
            );
        }
    }
}
