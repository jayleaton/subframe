//! Minimal `rk` CLI entrypoint for inspecting ABI version, endpoints, and mock core readiness.

use rk_abi::RK_ABI_VERSION;
use rk_mock_core::MockCore;
use rk_server::ENDPOINTS;
use std::process::ExitCode;

fn run(args: &[String]) -> Result<String, String> {
    match args.first().map(String::as_str) {
        None | Some("info") => {
            let core = MockCore::default();
            Ok(format!(
                "recipe-kit {} (abi v{}, default mock backend={}, endpoints={})",
                env!("CARGO_PKG_VERSION"),
                RK_ABI_VERSION,
                core.caps().backend.as_str(),
                ENDPOINTS.join(",")
            ))
        }
        Some("--version" | "-V") => Ok(format!("rk {}", env!("CARGO_PKG_VERSION"))),
        Some("check-abi") => {
            let core = MockCore::default();
            if core.caps().is_compatible() {
                Ok(format!("abi v{RK_ABI_VERSION}: ok"))
            } else {
                Err("mock core ABI mismatch".to_string())
            }
        }
        Some(other) => Err(format!(
            "unknown subcommand '{other}' (expected: info, check-abi, --version)"
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("rk: {err}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_info_and_abi_check_succeed() {
        let info = run(&["info".to_string()]).expect("info succeeds");
        assert!(info.contains("abi v1"));
        assert!(info.contains("/v1/chat/completions"));
        let abi = run(&["check-abi".to_string()]).expect("check-abi succeeds");
        assert_eq!(abi, "abi v1: ok");
    }
}
