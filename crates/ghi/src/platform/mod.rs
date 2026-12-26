//! The operating system surfaces an application runs on: windows and human interface devices.

pub mod hid;
pub mod window;
pub mod xr;

/// Opens the web page at `url` in the user's browser, without waiting for the browser to start.
///
/// Pass only addresses the application wrote itself, since the system opens whatever `url` names.
pub fn open_url(url: &str) -> Result<(), String> {
	// The system's own opener, which a slow browser start blocks instead of the caller.
	let mut opener = if cfg!(target_os = "macos") {
		std::process::Command::new("/usr/bin/open")
	} else if cfg!(windows) {
		let mut opener = std::process::Command::new("rundll32.exe");
		opener.arg("url.dll,FileProtocolHandler");
		opener
	} else {
		std::process::Command::new("xdg-open")
	};
	let mut opener = opener.arg(url).spawn().map_err(|error| {
		format!("The page {url} didn't open ({error}). The most likely cause is that the system has no command that opens a browser, such as `xdg-open` on Linux. Install it, or open the page by hand.")
	})?;
	// Its exit has to be read once it ends, which can take as long as the browser runs.
	std::thread::spawn(move || opener.wait());
	Ok(())
}
