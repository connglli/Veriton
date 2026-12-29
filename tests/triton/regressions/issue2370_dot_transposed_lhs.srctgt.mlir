// Upstream Triton regression: python/test/unit/language/test_core.py (issue #2370)
// Transposing A before tt.dot(A^T, B) vs omitting the transpose produces wrong matrix products.
// TEST-ARGS: --concrete-precheck
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<2x2xf32> -> tensor<2x2xf32>
    %c = tt.dot %at, %b, %z, inputPrecision = ieee : tensor<2x2xf32> * tensor<2x2xf32> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }

  tt.func public @tgt(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %c = tt.dot %a, %b, %z, inputPrecision = ieee : tensor<2x2xf32> * tensor<2x2xf32> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }
}
