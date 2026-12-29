// Upstream Triton regression: python/test/unit/language/test_core.py (test_gather)
// 3-way check on 2D gather axis 0 vs axis 1: GPU vs veriton-eval, GPU --diff, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:10,20,30,40 --arg=1=buf:i32:1,0,0,1 --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/gather_wrong_axis.tgt.mlir --arg=0=buf:i32:10,20,30,40 --arg=1=buf:i32:1,0,0,1 --arg=2=buf:i32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/gather_wrong_axis.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_gather(%S: !tt.ptr<i32>, %I: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %off = tt.reshape %r : tensor<4xi32> -> tensor<2x2xi32>
    %sb = tt.splat %S : !tt.ptr<i32> -> tensor<2x2x!tt.ptr<i32>>
    %sp = tt.addptr %sb, %off : tensor<2x2x!tt.ptr<i32>>, tensor<2x2xi32>
    %src = tt.load %sp : tensor<2x2x!tt.ptr<i32>>
    %ib = tt.splat %I : !tt.ptr<i32> -> tensor<2x2x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %off : tensor<2x2x!tt.ptr<i32>>, tensor<2x2xi32>
    %idx = tt.load %ip : tensor<2x2x!tt.ptr<i32>>
    %g = tt.gather %src[%idx] {axis = 0 : i32} : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<2x2x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<2x2x!tt.ptr<i32>>, tensor<2x2xi32>
    tt.store %op, %g : tensor<2x2x!tt.ptr<i32>>
    tt.return
  }
}
