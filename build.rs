use std::fs;

fn main() {
    println!("cargo:rerun-if-changed=src_cpp/");

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .flag_if_supported("-std=c++17")
        .include("cpp_src");

    for entry in fs::read_dir("cpp_src").expect("Error reading cpp_src/") {
        let path = entry.unwrap().path();

        if path.is_file() {
            if let Some(ext) = path.extension() {
                if ext == "cpp" || ext == "c" {
                    build.file(&path);
                }
            }
        }
    }

    build.compile("sphincs_lib");
    println!("cargo:rustc-link-lib=crypto");
}
