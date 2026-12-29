// Upstream Triton regression: python/test/unit/language/test_core.py (issue #3370 fp8 dot)
// Reinterpreting f8E4M3FN operands as f8E5M2 before dot corrupts matrix products.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<2x2xf8E4M3FN>, %b: tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %c = tt.dot %a, %b, %z, inputPrecision = ieee : tensor<2x2xf8E4M3FN> * tensor<2x2xf8E4M3FN> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }

  tt.func public @tgt(%a: tensor<2x2xf8E4M3FN>, %b: tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %a5 = tt.bitcast %a : tensor<2x2xf8E4M3FN> -> tensor<2x2xf8E5M2>
    %b5 = tt.bitcast %b : tensor<2x2xf8E4M3FN> -> tensor<2x2xf8E5M2>
    %c = tt.dot %a5, %b5, %z, inputPrecision = ieee : tensor<2x2xf8E5M2> * tensor<2x2xf8E5M2> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }
}
