// Upstream Triton executable test: remf, divsi, and remsi on GPU
// Live GPU vs veriton-eval bit-exact cross-check across signed/negative edge operands.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:-7,7,-7,0 --arg=1=buf:i32:2,-2,-2,3 --arg=2=buf:f32:7.5,-7.5,5.0,-5.0 --arg=3=buf:f32:2.0,2.0,-2.0,-2.0 --arg=4=buf:i32:4 --arg=5=buf:i32:4 --arg=6=buf:f32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_divrem(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>, %FA: !tt.ptr<f32>, %FB: !tt.ptr<f32>, %O0: !tt.ptr<i32>, %O1: !tt.ptr<i32>, %O2: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i32>>
    %bb = tt.splat %B : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i32>>
    %fab = tt.splat %FA : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %fap = tt.addptr %fab, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %fa = tt.load %fap : tensor<4x!tt.ptr<f32>>
    %fbb = tt.splat %FB : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %fbp = tt.addptr %fbb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %fb = tt.load %fbp : tensor<4x!tt.ptr<f32>>
    %q = arith.divsi %a, %b : tensor<4xi32>
    %r = arith.remsi %a, %b : tensor<4xi32>
    %fr = arith.remf %fa, %fb : tensor<4xf32>
    %b0 = tt.splat %O0 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p0 = tt.addptr %b0, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %p0, %q : tensor<4x!tt.ptr<i32>>
    %b1 = tt.splat %O1 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p1 = tt.addptr %b1, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %p1, %r : tensor<4x!tt.ptr<i32>>
    %b2 = tt.splat %O2 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p2 = tt.addptr %b2, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p2, %fr : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
