//! Native `f3d` binary entry point.

#![forbid(unsafe_code)]

use std::env;
use std::io::{self, Write};
use std::process::ExitCode;

fn serve(args: &[String]) -> Result<ExitCode, f3d_cli::CliError> {
    let mut server = f3d_cli::serve_command(args)?;
    #[cfg(unix)]
    let error = std::os::unix::process::CommandExt::exec(&mut server);
    #[cfg(not(unix))]
    let error = match server.status() {
        Ok(status) => {
            return Ok(if status.success() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            });
        }
        Err(error) => error,
    };
    Err(f3d_cli::CliError::ApplicationFailed(format!(
        "could not start Node.js: {error}"
    )))
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args().skip(1).collect();
    let command = args.first().map(String::as_str);
    let result = if command == Some("serve") {
        serve(&args[1..])
    } else {
        f3d_cli::run_cli(&args).and_then(|output| match writeln!(io::stdout().lock(), "{output}") {
            Ok(()) => Ok(ExitCode::SUCCESS),
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(ExitCode::SUCCESS),
            Err(e) => Err(f3d_cli::CliError::ApplicationFailed(format!(
                "cannot write stdout: {e}"
            ))),
        })
    };
    match result {
        Ok(status) => status,
        Err(err) => {
            if let f3d_cli::CliError::VerifyFailed { report, .. } = &err
                && report.starts_with('{')
            {
                // Keep structured verification failures readable as JSON or JSONL.
                eprintln!("{report}");
            } else if matches!(command, Some("build" | "inspect" | "serve" | "explain"))
                && args.windows(2).any(|pair| pair == ["--format", "json"])
            {
                eprintln!(
                    "{}",
                    serde_json::json!({
                        "schema_version": "1.0.0", "command": command, "error": err.to_string()
                    })
                );
            } else {
                eprintln!("{err}");
            }
            ExitCode::FAILURE
        }
    }
}
