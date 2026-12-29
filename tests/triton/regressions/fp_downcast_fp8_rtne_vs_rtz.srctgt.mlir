// Upstream Triton regression: python/test/unit/language/test_conversions.py
// Downcasting f32 -> f8E4M3FN with rtne vs rtz disagrees on halfway/rounding values.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xf32>) -> tensor<4xf8E4M3FN> {
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<4xf32> -> tensor<4xf8E4M3FN>
    tt.return %y : tensor<4xf8E4M3FN>
  }

  tt.func public @tgt(%x: tensor<4xf32>) -> tensor<4xf8E4M3FN> {
    %y = tt.fp_to_fp %x, rounding = rtz : tensor<4xf32> -> tensor<4xf8E4M3FN>
    tt.return %y : tensor<4xf8E4M3FN>
  }
}
