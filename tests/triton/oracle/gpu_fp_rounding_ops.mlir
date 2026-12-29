// Upstream Triton executable test: python/test/unit/language/test_core.py (floor, ceil, fptosi trunc)
// Live GPU vs veriton-eval bit-exact cross-check on IEEE FP floor, ceil, and truncating fptosi.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:-2.5,-0.5,0.5,2.5 --arg=1=buf:f32:4 --arg=2=buf:f32:4 --arg=3=buf:i32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_fp_round(%X: !tt.ptr<f32>, %O0: !tt.ptr<f32>, %O1: !tt.ptr<f32>, %O2: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<f32>>
    %r0 = math.floor %x : tensor<4xf32>
    %r1 = math.ceil %x : tensor<4xf32>
    %r2 = arith.fptosi %x : tensor<4xf32> to tensor<4xi32>
    %b0 = tt.splat %O0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p0 = tt.addptr %b0, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p0, %r0 : tensor<4x!tt.ptr<f32>>
    %b1 = tt.splat %O1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p1 = tt.addptr %b1, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p1, %r1 : tensor<4x!tt.ptr<f32>>
    %b2 = tt.splat %O2 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p2 = tt.addptr %b2, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %p2, %r2 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
