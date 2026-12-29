// Upstream Triton regression: python/test/unit/language/test_core.py (test_cast_fp8_rounding)
// Underflowing -2^-17 to f8E5M2 must preserve -0.0; flushing tiny values to +0.0 loses the sign bit.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f32) -> f8E5M2 {
    %r = tt.fp_to_fp %x, rounding = rtne : f32 -> f8E5M2
    tt.return %r : f8E5M2
  }

  tt.func public @tgt(%x: f32) -> f8E5M2 {
    %r = tt.fp_to_fp %x, rounding = rtne : f32 -> f8E5M2
    %z = arith.constant 0.0 : f8E5M2
    %is_zero = arith.cmpf oeq, %r, %z : f8E5M2
    %fixed = arith.select %is_zero, %z, %r : f8E5M2
    tt.return %fixed : f8E5M2
  }
}
