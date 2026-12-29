// Upstream Triton regression: python/test/unit/language/test_core.py (test_bfloat16_mul_rounds_to_nearest_even)
// bf16 multiplication must round to nearest even; truncating (rtz) from f32 product is off by 1 ULP.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xbf16>, %y: tensor<4xbf16>) -> tensor<4xbf16> {
    %z = arith.mulf %x, %y : tensor<4xbf16>
    tt.return %z : tensor<4xbf16>
  }

  tt.func public @tgt(%x: tensor<4xbf16>, %y: tensor<4xbf16>) -> tensor<4xbf16> {
    %xf = arith.extf %x : tensor<4xbf16> to tensor<4xf32>
    %yf = arith.extf %y : tensor<4xbf16> to tensor<4xf32>
    %pf = arith.mulf %xf, %yf : tensor<4xf32>
    %z = tt.fp_to_fp %pf, rounding = rtz : tensor<4xf32> -> tensor<4xbf16>
    tt.return %z : tensor<4xbf16>
  }
}
