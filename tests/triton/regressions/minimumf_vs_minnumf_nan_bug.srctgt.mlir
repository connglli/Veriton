// Upstream Triton regression: python/test/unit/language/test_core.py (test_propagate_nan)
// Replacing arith.minimumf (propagates NaN) with arith.minnumf (ignores NaN) is unsound.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: f32, %b: f32) -> f32 {
    %r = arith.minimumf %a, %b : f32
    tt.return %r : f32
  }

  tt.func public @tgt(%a: f32, %b: f32) -> f32 {
    %r = arith.minnumf %a, %b : f32
    tt.return %r : f32
  }
}
