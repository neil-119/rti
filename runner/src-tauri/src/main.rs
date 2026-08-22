#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    std::thread::spawn(|| {
        rti_runner::start_asset_server_standalone();
    });
    rti_runner::run()
}
