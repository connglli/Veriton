// Upstream Triton regression: python/test/unit/language/test_core.py (test_cast_bf16_rounding)
// Double rounding f64 -> f32 -> bf16 diverges from single-rounding f64 -> bf16 at 1 + 2^-8 + 2^-40.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f64) -> bf16 {
    %r = arith.truncf %x : f64 to bf16
    tt.return %r : bf16
  }

  tt.func public @tgt(%x: f64) -> bf16 {
    %mid = arith.truncf %x : f64 to f32
    %r = arith.truncf %mid : f32 to bf16
    tt.return %r : bf16
  }
}
