// Upstream Triton regression: python/test/unit/language/test_core.py (test_fdiv_ieee_rounding)
// Replacing exact IEEE f32 division with reciprocal-multiply (a * (1.0 / b)) loses rounding accuracy.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: f32, %b: f32) -> f32 {
    %r = tt.precise_divf %a, %b : f32
    tt.return %r : f32
  }

  tt.func public @tgt(%a: f32, %b: f32) -> f32 {
    %c1 = arith.constant 1.0 : f32
    %inv = arith.divf %c1, %b : f32
    %r = arith.mulf %a, %inv : f32
    tt.return %r : f32
  }
}
