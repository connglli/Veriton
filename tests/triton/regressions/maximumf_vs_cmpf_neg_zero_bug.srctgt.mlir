// Upstream Triton regression: python/test/unit/language/test_standard.py (test_maximum_minium)
// arith.maximumf(+0.0, -0.0) returns +0.0, whereas select(a > b, a, b) returns -0.0.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: f32, %b: f32) -> f32 {
    %r = arith.maximumf %a, %b : f32
    tt.return %r : f32
  }

  tt.func public @tgt(%a: f32, %b: f32) -> f32 {
    %gt = arith.cmpf ogt, %a, %b : f32
    %r = arith.select %gt, %a, %b : f32
    tt.return %r : f32
  }
}
