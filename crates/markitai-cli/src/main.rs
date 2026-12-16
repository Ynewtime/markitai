// The program is the library's; this is its executable.
fn main() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    markitai_cli::claim_ready_pipe(&args);
    #[cfg(target_os = "macos")]
    markitai_core::start_vision_reader();
    std::process::exit(markitai_cli::run(args));
}
