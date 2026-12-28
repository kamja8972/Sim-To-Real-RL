//! D7/ONNX session cache: same path -> the same Arc (one load per thread),
//! different paths -> distinct sessions.

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = <repo>/engine/crates/engine-ort
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn session_cache_same_path_returns_same_arc() {
    let root = repo_root();
    let p = root.join("models").join("hrl_router").join("router.onnx");
    let a = engine_ort::cached_session(&p).expect("load 1");
    let b = engine_ort::cached_session(&p).expect("load 2");
    assert!(std::sync::Arc::ptr_eq(&a, &b), "same path must hit the cache");
    // both handles infer identically
    let x = vec![0.5f32; 7];
    let r1 = a.infer_batch(&x, 1, 7).expect("infer 1");
    let r2 = b.infer_batch(&x, 1, 7).expect("infer 2");
    assert_eq!(r1, r2);
}

#[test]
fn session_cache_different_paths_are_distinct() {
    let root = repo_root();
    let p1 = root.join("models").join("hrl_router").join("router.onnx");
    // a second copy of the whole model dir under a different path (the router
    // stores its weights in external data: router.onnx.data must travel too)
    let src_dir = p1.parent().expect("model dir");
    let p2_dir = std::env::temp_dir().join("session_cache_router_dir");
    if p2_dir.exists() {
        std::fs::remove_dir_all(&p2_dir).expect("clean");
    }
    std::fs::create_dir_all(&p2_dir).expect("mkdir");
    for entry in std::fs::read_dir(src_dir).expect("read_dir") {
        let e = entry.expect("entry");
        if e.path().is_file() {
            std::fs::copy(e.path(), p2_dir.join(e.file_name())).expect("copy file");
        }
    }
    let p2 = p2_dir.join("router.onnx");
    let a = engine_ort::cached_session(&p1).expect("load p1");
    let b = engine_ort::cached_session(&p2).expect("load p2");
    assert!(!std::sync::Arc::ptr_eq(&a, &b), "different paths = different sessions");
    // but identical weights -> identical inference
    let x = vec![0.5f32; 7];
    assert_eq!(
        a.infer_batch(&x, 1, 7).expect("infer a"),
        b.infer_batch(&x, 1, 7).expect("infer b")
    );
    std::fs::remove_dir_all(&p2_dir).ok();
}
