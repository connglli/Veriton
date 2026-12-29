// Upstream Triton regression: python/test/unit/language/test_core.py (test_math_fma_rounding_mode)
// Changing math.fma directed rounding mode from downward to upward miscompiles.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f32, %y: f32, %w: f32) -> f32 {
    %z = math.fma %x, %y, %w downward : f32
    tt.return %z : f32
  }

  tt.func public @tgt(%x: f32, %y: f32, %w: f32) -> f32 {
    %z = math.fma %x, %y, %w upward : f32
    tt.return %z : f32
  }
}
