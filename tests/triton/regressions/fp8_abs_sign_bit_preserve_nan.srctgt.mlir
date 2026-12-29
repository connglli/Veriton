// Upstream Triton regression: python/test/unit/language/test_core.py (test_abs_fp8)
// Implementing abs(x) via select(x < 0, -x, x) fails to clear the sign bit on -0.0.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f8E5M2) -> f8E5M2 {
    %r = math.absf %x : f8E5M2
    tt.return %r : f8E5M2
  }

  tt.func public @tgt(%x: f8E5M2) -> f8E5M2 {
    %z = arith.constant 0.0 : f8E5M2
    %neg = arith.negf %x : f8E5M2
    %lt = arith.cmpf olt, %x, %z : f8E5M2
    %r = arith.select %lt, %neg, %x : f8E5M2
    tt.return %r : f8E5M2
  }
}
