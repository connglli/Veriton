// Upstream Triton regression: python/test/unit/language/test_core.py (test_neg_preserves_signed_zero)
// 3-way check on [+0.0, -0.0]: GPU vs veriton-eval, GPU --diff vs buggy (0.0 - x), and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0.0,-0.0 --arg=1=buf:f32:2 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/neg_signed_zero.tgt.mlir --arg=0=buf:f32:0.0,-0.0 --arg=1=buf:f32:2 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/neg_signed_zero.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_neg_signed_zero(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %xbp = tt.splat %X : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
    %xptrs = tt.addptr %xbp, %off : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
    %x = tt.load %xptrs : tensor<2x!tt.ptr<f32>>
    %y = arith.negf %x : tensor<2xf32>
    %ybp = tt.splat %Y : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
    %yptrs = tt.addptr %ybp, %off : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
    tt.store %yptrs, %y : tensor<2x!tt.ptr<f32>>
    tt.return
  }
}
