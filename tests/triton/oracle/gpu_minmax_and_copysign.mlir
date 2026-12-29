// Upstream Triton executable test: minimumf, maximumf, minnumf, and maxnumf on GPU
// Live GPU vs veriton-eval bit-exact cross-check on NaN, -0.0, +0.0, and infinities.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0x80000000,0x7fc00000,1.0,0xff800000 --arg=1=buf:f32:0.0,1.0,0x7fc00000,0x7f800000 --arg=2=buf:f32:4 --arg=3=buf:f32:4 --arg=4=buf:f32:4 --arg=5=buf:f32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_minmax4(%A: !tt.ptr<f32>, %B: !tt.ptr<f32>, %O0: !tt.ptr<f32>, %O1: !tt.ptr<f32>, %O2: !tt.ptr<f32>, %O3: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<f32>>
    %bb = tt.splat %B : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<f32>>
    %r0 = arith.minimumf %a, %b : tensor<4xf32>
    %r1 = arith.maximumf %a, %b : tensor<4xf32>
    %r2 = arith.minnumf %a, %b : tensor<4xf32>
    %r3 = arith.maxnumf %a, %b : tensor<4xf32>
    %b0 = tt.splat %O0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p0 = tt.addptr %b0, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p0, %r0 : tensor<4x!tt.ptr<f32>>
    %b1 = tt.splat %O1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p1 = tt.addptr %b1, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p1, %r1 : tensor<4x!tt.ptr<f32>>
    %b2 = tt.splat %O2 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p2 = tt.addptr %b2, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p2, %r2 : tensor<4x!tt.ptr<f32>>
    %b3 = tt.splat %O3 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p3 = tt.addptr %b3, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p3, %r3 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
