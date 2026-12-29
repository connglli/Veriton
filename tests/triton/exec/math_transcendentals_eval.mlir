// Upstream Triton executable test: python/test/unit/language/test_core.py (test_math_op)
// Verifies exp, exp2, log, log2, sin, cos, rsqrt, erf, and tanh on exact anchor points via veriton-eval.
// RUN: %veriton-eval --eval --arg=0="[0.0, 1.0]" --arg=1="[1.0, 4.0]" %s | grep -qF "ret_0 = [1 (0x3f800000), 2.71828175 (0x402df854)]"
// RUN: %veriton-eval --eval --arg=0="[0.0, 1.0]" --arg=1="[1.0, 4.0]" %s | grep -qF "ret_1 = [1 (0x3f800000), 2 (0x40000000)]"
// RUN: %veriton-eval --eval --arg=0="[0.0, 1.0]" --arg=1="[1.0, 4.0]" %s | grep -qF "ret_2 = [0 (0x0), 2 (0x40000000)]"
// RUN: %veriton-eval --eval --arg=0="[0.0, 1.0]" --arg=1="[1.0, 4.0]" %s | grep -qF "ret_3 = [1 (0x3f800000), 0.5 (0x3f000000)]"
// RUN: %veriton-eval --eval --arg=0="[0.0, 1.0]" --arg=1="[1.0, 4.0]" %s | grep -qF "ret_4 = [0 (0x0), 0.841470957 (0x3f576aa4)]"
// RUN: %veriton-eval --eval --arg=0="[0.0, 1.0]" --arg=1="[1.0, 4.0]" %s | grep -qF "ret_5 = [1 (0x3f800000), 0.540302277 (0x3f0a5140)]"
// RUN: %veriton-eval --eval --arg=0="[0.0, 1.0]" --arg=1="[1.0, 4.0]" %s | grep -qF "ret_6 = [0 (0x0), 0.842700779 (0x3f57bb3d)]"
// RUN: %veriton-eval --eval --arg=0="[0.0, 1.0]" --arg=1="[1.0, 4.0]" %s | grep -qF "ret_7 = [0 (0x0), 0.761594176 (0x3f42f7d6)]"
module {
  tt.func public @math_transcendentals(%x: tensor<2xf32>, %p: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) {
    %e = math.exp %x : tensor<2xf32>
    %e2 = math.exp2 %x : tensor<2xf32>
    %l2 = math.log2 %p : tensor<2xf32>
    %rs = math.rsqrt %p : tensor<2xf32>
    %sn = math.sin %x : tensor<2xf32>
    %cs = math.cos %x : tensor<2xf32>
    %er = math.erf %x : tensor<2xf32>
    %th = math.tanh %x : tensor<2xf32>
    tt.return %e, %e2, %l2, %rs, %sn, %cs, %er, %th : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
  }
}
