use std::process::Command;

// Uses `toggle` because it resolves a runtime path without opening a window.
#[test]
fn refuses_to_run_without_private_runtime_dir() {
    for dir in [None, Some("")] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_lorito"));
        cmd.arg("toggle").env_remove("XDG_RUNTIME_DIR");
        if let Some(dir) = dir {
            cmd.env("XDG_RUNTIME_DIR", dir);
        }
        let out = cmd.output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(err.contains("XDG_RUNTIME_DIR"), "{err}");
    }
}
