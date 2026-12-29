// Upstream Triton regression: python/test/unit/language/test_conversions.py
// Downcasting f32 -> f16 with rtne vs rtz disagrees on rounding boundaries.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xf32>) -> tensor<4xf16> {
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<4xf32> -> tensor<4xf16>
    tt.return %y : tensor<4xf16>
  }

  tt.func public @tgt(%x: tensor<4xf32>) -> tensor<4xf16> {
    %y = tt.fp_to_fp %x, rounding = rtz : tensor<4xf32> -> tensor<4xf16>
    tt.return %y : tensor<4xf16>
  }
}
