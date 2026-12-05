fn main() {
    #[cfg(windows)]
    winresource::WindowsResource::new().set_icon("../packaging/grapher.ico").compile().expect("the Windows icon");
}
