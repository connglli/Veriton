// Upstream Triton regression: python/test/unit/language/test_core.py (test_cast_fp8_rounding)
// OCP f8E4M3FN has no infinity (overflow yields NaN 0x7f), whereas clamping to 448.0 diverges.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f32) -> f8E4M3FN {
    %r = tt.fp_to_fp %x, rounding = rtne : f32 -> f8E4M3FN
    tt.return %r : f8E4M3FN
  }

  tt.func public @tgt(%x: f32) -> f8E4M3FN {
    %lo = arith.constant -448.0 : f32
    %hi = arith.constant 448.0 : f32
    %c = tt.clampf %x, %lo, %hi, propagateNan = all : f32
    %r = tt.fp_to_fp %c, rounding = rtne : f32 -> f8E4M3FN
    tt.return %r : f8E4M3FN
  }
}
