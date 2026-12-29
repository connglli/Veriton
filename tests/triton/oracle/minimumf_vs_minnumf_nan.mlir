// Upstream Triton regression: python/test/unit/language/test_core.py (test_propagate_nan)
// 3-way check: GPU vs veriton-eval, GPU --diff vs minnumf bug, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0x7fc00000,1.0,-0.0,3.0 --arg=1=buf:f32:2.0,0x7fc00000,0.0,1.0 --arg=2=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/minimumf_vs_minnumf_nan.tgt.mlir --arg=0=buf:f32:0x7fc00000,1.0,-0.0,3.0 --arg=1=buf:f32:2.0,0x7fc00000,0.0,1.0 --arg=2=buf:f32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv --concrete-precheck %s %S/minimumf_vs_minnumf_nan.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_minf(%A: !tt.ptr<f32>, %B: !tt.ptr<f32>, %O: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<f32>>
    %bb = tt.splat %B : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<f32>>
    %r = arith.minimumf %a, %b : tensor<4xf32>
    %ob = tt.splat %O : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
