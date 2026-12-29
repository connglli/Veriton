// Upstream Triton regression: python/test/unit/language/test_core.py (issue #2750 chain-dot)
// Dropping the incoming accumulator on the second dot in a chain loses prior contributions.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<2x2xbf16>, %b: tensor<2x2xbf16>, %c: tensor<2x2xbf16>, %acc: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %d0 = tt.dot %a, %b, %z, inputPrecision = ieee : tensor<2x2xbf16> * tensor<2x2xbf16> -> tensor<2x2xf32>
    %d0b = arith.truncf %d0 : tensor<2x2xf32> to tensor<2x2xbf16>
    %d1 = tt.dot %d0b, %c, %acc, inputPrecision = ieee : tensor<2x2xbf16> * tensor<2x2xbf16> -> tensor<2x2xf32>
    tt.return %d1 : tensor<2x2xf32>
  }

  tt.func public @tgt(%a: tensor<2x2xbf16>, %b: tensor<2x2xbf16>, %c: tensor<2x2xbf16>, %acc: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %d0 = tt.dot %a, %b, %z, inputPrecision = ieee : tensor<2x2xbf16> * tensor<2x2xbf16> -> tensor<2x2xf32>
    %d0b = arith.truncf %d0 : tensor<2x2xf32> to tensor<2x2xbf16>
    %d1 = tt.dot %d0b, %c, %z, inputPrecision = ieee : tensor<2x2xbf16> * tensor<2x2xbf16> -> tensor<2x2xf32>
    tt.return %d1 : tensor<2x2xf32>
  }
}
