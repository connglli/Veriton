// Upstream Triton regression: python/test/unit/language/test_core.py (floor vs trunc on negative floats)
// 3-way check on [-2.5, -0.5, 0.5, 2.5]: GPU vs veriton-eval, GPU --diff vs ceil/trunc bug, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:-2.5,-0.5,0.5,2.5 --arg=1=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/round_vs_roundeven.tgt.mlir --arg=0=buf:f32:-2.5,-0.5,0.5,2.5 --arg=1=buf:f32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv --concrete-precheck %s %S/round_vs_roundeven.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_floor(%X: !tt.ptr<f32>, %O: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<f32>>
    %r = math.floor %x : tensor<4xf32>
    %ob = tt.splat %O : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
