#![cfg_attr(all(not(debug_assertions), feature = "desktop"), windows_subsystem = "windows")]

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "login" || a == "--login") {
        #[cfg(feature = "desktop")]
        {
            rti_runner::run_login_cli();
            return;
        }
        #[cfg(not(feature = "desktop"))]
        {
            eprintln!("[Auth] Interactive browser login is unavailable in headless builds. Set RTI_RUNNER_REFRESH_TOKEN instead.");
            std::process::exit(1);
        }
    }
    if args.iter().any(|a| a == "logout" || a == "--logout") {
        rti_runner::run_logout_cli();
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "download-model" || a == "--download-model") {
        let model_id = args.get(pos + 1).map(|s| s.as_str()).unwrap_or("");
        let quant_id = args.get(pos + 2).map(|s| s.as_str()).unwrap_or("");
        if model_id.is_empty() || quant_id.is_empty() {
            eprintln!("Usage: rti-runner download-model <model_id> <quant_id>");
            std::process::exit(1);
        }
        rti_runner::run_download_model_cli(model_id, quant_id);
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "install-model" || a == "--install-model") {
        let family = args.get(pos + 1).map(|s| s.as_str()).unwrap_or("");
        let quant_id = args.get(pos + 2).map(|s| s.as_str()).filter(|s| !s.starts_with('-'));
        if family.is_empty() {
            eprintln!("Usage: rti-runner install-model <family> [quant_id]");
            std::process::exit(1);
        }
        rti_runner::run_install_model_cli(family, quant_id);
        return;
    }

    if args.iter().any(|a| {
        a == "--auto-unload-models"
            || a == "-auto-unload-models"
            || a == "--unload-models"
            || a == "-unload-models"
    }) {
        std::env::set_var("RTI_AUTO_UNLOAD_MODELS", "true");
    }

    if args.iter().any(|a| a == "--headless" || a == "-headless" || a == "cli" || a == "--cli") {
        rti_runner::run_cli();
        return;
    }

    #[cfg(feature = "desktop")]
    {
        rti_runner::run();
    }
    #[cfg(not(feature = "desktop"))]
    {
        rti_runner::run_cli();
    }
}
