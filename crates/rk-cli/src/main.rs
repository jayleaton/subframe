//! Minimal `rk` CLI entrypoint for inspecting ABI version, endpoints, and mock core readiness.

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, RK_ABI_VERSION_MAJOR, RK_ABI_VERSION_MINOR,
    WeightLoadConfig,
};
use rk_server::ENDPOINTS;
use std::process::ExitCode;

fn load_mock_metadata() -> Result<rk_abi::CoreMetadata, String> {
    let lib =
        CoreLibrary::from_static_vtable(rk_mock_core::vtable()).map_err(|err| err.to_string())?;
    let mut core =
        CoreHandle::create(lib, &CoreCreateConfig::default()).map_err(|err| err.to_string())?;
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .map_err(|err| err.to_string())?;
    core.snapshot_metadata().map_err(|err| err.to_string())
}

fn run(args: &[String]) -> Result<String, String> {
    match args.first().map(String::as_str) {
        None | Some("info") => {
            let meta = load_mock_metadata()?;
            Ok(format!(
                "recipe-kit {} (abi v{}.{}, default mock backend={}, model={}, endpoints={})",
                env!("CARGO_PKG_VERSION"),
                RK_ABI_VERSION_MAJOR,
                RK_ABI_VERSION_MINOR,
                meta.backend_name(),
                meta.model_id(),
                ENDPOINTS.join(",")
            ))
        }
        Some("--version" | "-V") => Ok(format!("rk {}", env!("CARGO_PKG_VERSION"))),
        Some("check-abi") => {
            let meta = load_mock_metadata()?;
            if meta.is_compatible() {
                Ok(format!(
                    "abi v{RK_ABI_VERSION_MAJOR}.{RK_ABI_VERSION_MINOR}: ok"
                ))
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
        assert!(info.contains("abi v1.0"));
        assert!(info.contains("cpu_mock"));
        assert!(info.contains("/v1/chat/completions"));
        let abi = run(&["check-abi".to_string()]).expect("check-abi succeeds");
        assert_eq!(abi, "abi v1.0: ok");
    }
}
