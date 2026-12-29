// Upstream Triton regression: python/test/unit/language/test_core.py (test_cast_bf16_rounding)
// Converting i64 -> f32 -> bf16 double-rounds midpoints like 2^62 + 2^54 + 1.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i64) -> bf16 {
    %r = arith.sitofp %x : i64 to bf16
    tt.return %r : bf16
  }

  tt.func public @tgt(%x: i64) -> bf16 {
    %mid = arith.sitofp %x : i64 to f32
    %r = arith.truncf %mid : f32 to bf16
    tt.return %r : bf16
  }
}
