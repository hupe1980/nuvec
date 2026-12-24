fn main() {
    napi_build::setup();
    // Without these, the install name and the debug map contain the build directory.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo::rustc-cdylib-link-arg=-Wl,-S,-x,-install_name,@rpath/nuvec.node");
    }
}
