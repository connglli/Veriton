// Upstream Triton executable test: python/test/unit/language/test_core.py (test_dot f32 ieee)
// Live GPU vs veriton-eval bit-exact cross-check on 16x16x16 f32 IEEE dot with transposed LHS.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:256 --arg=1=buf:f32:256 --arg=2=buf:f32:256 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_dot_f32(%A: !tt.ptr<f32>, %B: !tt.ptr<f32>, %C: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %off = tt.reshape %r : tensor<256xi32> -> tensor<16x16xi32>
    %ab = tt.splat %A : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
    %ap = tt.addptr %ab, %off : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    %a = tt.load %ap : tensor<16x16x!tt.ptr<f32>>
    %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<16x16xf32> -> tensor<16x16xf32>
    %bb = tt.splat %B : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
    %bp = tt.addptr %bb, %off : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    %b = tt.load %bp : tensor<16x16x!tt.ptr<f32>>
    %z = arith.constant dense<0.0> : tensor<16x16xf32>
    %c = tt.dot %at, %b, %z, inputPrecision = ieee : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %cb = tt.splat %C : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
    %cp = tt.addptr %cb, %off : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    tt.store %cp, %c : tensor<16x16x!tt.ptr<f32>>
    tt.return
  }
}
