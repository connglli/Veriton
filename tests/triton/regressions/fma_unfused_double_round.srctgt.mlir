// Upstream Triton regression: python/test/unit/language/test_core.py (test_math_fma_op_edge_cases)
// math.fma performs single rounding without intermediate overflow; splitting into
// mulf + addf causes double rounding and spurious overflow.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f32, %y: f32, %w: f32) -> f32 {
    %z = math.fma %x, %y, %w : f32
    tt.return %z : f32
  }

  tt.func public @tgt(%x: f32, %y: f32, %w: f32) -> f32 {
    %p = arith.mulf %x, %y : f32
    %z = arith.addf %p, %w : f32
    tt.return %z : f32
  }
}
