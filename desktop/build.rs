// Windows: give kani-desktop.exe its icon and version details (needs windres, which mingw-w64 provides).
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut resource = winresource::WindowsResource::new();
        resource
            .set_icon("assets/icon.ico")
            .set("ProductName", "Kani")
            .set("FileDescription", "Kani AI assistant")
            .set("CompanyName", "Kelus Corp.")
            .set("LegalCopyright", "Kelus Corp.");
        if let Err(error) = resource.compile() {
            println!("cargo:warning=no Windows icon: {error}");
        }
    }
}
