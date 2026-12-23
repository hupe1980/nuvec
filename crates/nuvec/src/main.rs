//! The `nuvec` command.

fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(nuvec::cli::main(std::env::args().skip(1)))
}
