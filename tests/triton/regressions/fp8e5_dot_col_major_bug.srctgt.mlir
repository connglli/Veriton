// Upstream Triton regression: python/test/regression/test_functional_regressions.py
// (test_permutation_ptxas_bug, f8E5M2 column-major W matmul).
// Wrongly reading W row-major instead of column-major in f8E5M2 tt.dot miscompiles.
// TEST-ARGS: --concrete-precheck
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<2x2xf8E5M2>, %w: tensor<2x2xf8E5M2>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %wt = tt.trans %w {order = array<i32: 1, 0>} : tensor<2x2xf8E5M2> -> tensor<2x2xf8E5M2>
    %c = tt.dot %x, %wt, %z, inputPrecision = ieee : tensor<2x2xf8E5M2> * tensor<2x2xf8E5M2> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }

  tt.func public @tgt(%x: tensor<2x2xf8E5M2>, %w: tensor<2x2xf8E5M2>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %c = tt.dot %x, %w, %z, inputPrecision = ieee : tensor<2x2xf8E5M2> * tensor<2x2xf8E5M2> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }
}
