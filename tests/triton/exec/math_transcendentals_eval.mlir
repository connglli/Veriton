// Upstream Triton executable test: python/test/unit/language/test_core.py (test_math_op)
// Verifies exp, exp2, log, log2, sin, cos, rsqrt, erf, and tanh on exact IEEE anchor points
// (portable across host libm implementations) via veriton-eval.
// RUN: %veriton-eval --eval --arg=0="[0.0, -0.0]" --arg=1="[1.0, 4.0]" %s > %t
// RUN: grep -qF "ret_0 = [1 (0x3f800000), 1 (0x3f800000)]" %t
// RUN: grep -qF "ret_1 = [2 (0x40000000), 16 (0x41800000)]" %t
// RUN: grep -qF "ret_2 = [0 (0x0), 0 (0x0)]" %t
// RUN: grep -qF "ret_3 = [0 (0x0), 2 (0x40000000)]" %t
// RUN: grep -qF "ret_4 = [1 (0x3f800000), 0.5 (0x3f000000)]" %t
// RUN: grep -qF "ret_5 = [0 (0x0), -0 (0x80000000)]" %t
// RUN: grep -qF "ret_6 = [1 (0x3f800000), 1 (0x3f800000)]" %t
// RUN: grep -qF "ret_7 = [0 (0x0), -0 (0x80000000)]" %t
// RUN: grep -qF "ret_8 = [0 (0x0), -0 (0x80000000)]" %t
module {
  tt.func public @math_transcendentals(%x: tensor<2xf32>, %p: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) {
    %e = math.exp %x : tensor<2xf32>
    %e2 = math.exp2 %p : tensor<2xf32>
    %lg = math.log %e : tensor<2xf32>
    %l2 = math.log2 %p : tensor<2xf32>
    %rs = math.rsqrt %p : tensor<2xf32>
    %sn = math.sin %x : tensor<2xf32>
    %cs = math.cos %x : tensor<2xf32>
    %er = math.erf %x : tensor<2xf32>
    %th = math.tanh %x : tensor<2xf32>
    tt.return %e, %e2, %lg, %l2, %rs, %sn, %cs, %er, %th : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
  }
}
