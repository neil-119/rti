#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "login" || a == "--login") {
        rti_runner::run_login_cli();
        return;
    }
    if args.iter().any(|a| a == "logout" || a == "--logout") {
        rti_runner::run_logout_cli();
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

    rti_runner::run()
}
