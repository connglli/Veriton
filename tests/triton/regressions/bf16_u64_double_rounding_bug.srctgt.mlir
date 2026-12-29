// Upstream Triton regression: python/test/unit/language/test_core.py (test_cast_bf16_rounding)
// Converting u64 -> f32 -> bf16 double-rounds midpoints near 2^63.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i64) -> bf16 {
    %r = arith.uitofp %x : i64 to bf16
    tt.return %r : bf16
  }

  tt.func public @tgt(%x: i64) -> bf16 {
    %mid = arith.uitofp %x : i64 to f32
    %r = arith.truncf %mid : f32 to bf16
    tt.return %r : bf16
  }
}
