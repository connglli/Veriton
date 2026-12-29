// Upstream Triton executable test: python/test/unit/language/test_core.py (test_dot, IEEE f16*f16->f32)
// Live GPU vs veriton-eval bit-exact cross-check on a 16x16 IEEE matrix multiplication.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=evalbuf:f16:256 --arg=1=evalbuf:f16:256 --arg=2=evalbuf:f32:256 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_dot_f16_f32(%A: !tt.ptr<f16>, %B: !tt.ptr<f16>, %C: !tt.ptr<f32>) {
    %c16 = arith.constant dense<16> : tensor<16x1xi32>
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %re0 = tt.expand_dims %r {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %row = arith.muli %re0, %c16 : tensor<16x1xi32>
    %re1 = tt.expand_dims %r {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %b0 = tt.broadcast %row : tensor<16x1xi32> -> tensor<16x16xi32>
    %b1 = tt.broadcast %re1 : tensor<1x16xi32> -> tensor<16x16xi32>
    %offs = arith.addi %b0, %b1 : tensor<16x16xi32>
    %ab = tt.splat %A : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
    %ap = tt.addptr %ab, %offs : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
    %a = tt.load %ap : tensor<16x16x!tt.ptr<f16>>
    %bb = tt.splat %B : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
    %bp = tt.addptr %bb, %offs : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
    %b = tt.load %bp : tensor<16x16x!tt.ptr<f16>>
    %c = tt.dot %a, %b, %zero, inputPrecision = ieee : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
    %cb = tt.splat %C : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
    %cp = tt.addptr %cb, %offs : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    tt.store %cp, %c : tensor<16x16x!tt.ptr<f32>>
    tt.return
  }
}
