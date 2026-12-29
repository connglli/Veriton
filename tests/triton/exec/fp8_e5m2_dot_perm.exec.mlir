// Upstream Triton executable regression: python/test/regression/test_functional_regressions.py
// (test_permutation_ptxas_bug, column-major f8E5M2 dot).
// Verified across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[0x3c, 0x40, 0x44, 0x48]" --arg=1="[0x3c, 0x00, 0x40, 0x3c]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x81 #b00000000000000000000000), (fp #b0 #x81 #b00000000000000000000000), (fp #b0 #x83 #b00000000000000000000000)]
module {
  tt.func public @fp8e5_col_major_dot(%x: tensor<2x2xf8E5M2>, %w: tensor<2x2xf8E5M2>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %wt = tt.trans %w {order = array<i32: 1, 0>} : tensor<2x2xf8E5M2> -> tensor<2x2xf8E5M2>
    %c = tt.dot %x, %wt, %z, inputPrecision = ieee : tensor<2x2xf8E5M2> * tensor<2x2xf8E5M2> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }
}
