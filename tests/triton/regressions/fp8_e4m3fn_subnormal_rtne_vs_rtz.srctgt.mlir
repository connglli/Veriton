// Upstream Triton regression: python/test/unit/language/test_core.py (test_cast_fp8_rounding)
// Downcasting f32 -> f8E4M3FN with RTZ instead of RTNE misrounds subnormals like 3 * 2^-10.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f32) -> f8E4M3FN {
    %r = tt.fp_to_fp %x, rounding = rtne : f32 -> f8E4M3FN
    tt.return %r : f8E4M3FN
  }

  tt.func public @tgt(%x: f32) -> f8E4M3FN {
    %r = tt.fp_to_fp %x, rounding = rtz : f32 -> f8E4M3FN
    tt.return %r : f8E4M3FN
  }
}
