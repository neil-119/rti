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

    std::thread::spawn(|| {
        rti_runner::start_asset_server_standalone();
    });
    rti_runner::run()
}
