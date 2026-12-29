// Upstream Triton regression: python/test/unit/language/test_core.py (test_sqrt_rn_special_values)
// Replacing precise_sqrt(x) with x * precise_divf(1.0, precise_sqrt(x)) yields NaN on x = 0.0.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f32) -> f32 {
    %r = tt.precise_sqrt %x : f32
    tt.return %r : f32
  }

  tt.func public @tgt(%x: f32) -> f32 {
    %c1 = arith.constant 1.0 : f32
    %s = tt.precise_sqrt %x : f32
    %inv = tt.precise_divf %c1, %s : f32
    %r = arith.mulf %x, %inv : f32
    tt.return %r : f32
  }
}
