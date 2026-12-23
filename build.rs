use std::path::PathBuf;
use std::process::Command;

fn main() {
    assert!(
        std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin"),
        "eMLX requires Apple Silicon and macOS"
    );
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let mut ar = Command::new("ar");
    println!("cargo::rerun-if-changed=native/mtl4.inc");
    println!("cargo::rerun-if-changed=native/profile.inc");
    println!("cargo::rerun-if-changed=native/attention.inc");
    println!("cargo::rerun-if-changed=native/hyper.inc");
    println!("cargo::rerun-if-changed=native/resident_moe.inc");
    println!("cargo::rerun-if-changed=native/swiglu.inc");
    println!("cargo::rerun-if-changed=native/quant.inc");
    println!("cargo::rerun-if-changed=native/dflash2.inc");
    println!("cargo::rerun-if-changed=native/muse_glimmer.inc");
    println!("cargo::rerun-if-changed=native/prefill.inc");
    println!("cargo::rerun-if-changed=native/mistral5.inc");
    println!("cargo::rerun-if-changed=native/qwen35.inc");
    println!("cargo::rerun-if-changed=native/vision.metal");
    ar.arg("rcs").arg(out.join("libemlx_metal.a"));
    for name in ["moe", "linear", "vision"] {
        let object = out.join(format!("{name}.o"));
        let source = format!("native/{name}.m");
        println!("cargo::rerun-if-changed={source}");
        let compile = Command::new("clang")
            .args(["-arch", "arm64", "-fobjc-arc", "-O3", "-Wall", "-Wextra", "-c"])
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .expect("could not launch Apple Clang");
        assert!(compile.success(), "compiling {source} failed");
        ar.arg(object);
    }
    let archive = ar.status().expect("could not launch ar");
    assert!(archive.success(), "archiving the Metal bridge failed");
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=emlx_metal");
    println!("cargo::rustc-link-lib=framework=Foundation");
    println!("cargo::rustc-link-lib=framework=Metal");
    println!("cargo::rustc-link-lib=framework=CoreGraphics");
    println!("cargo::rustc-link-lib=framework=ImageIO");
    println!("cargo::rustc-link-lib=objc");
}
