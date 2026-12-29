// Upstream Triton regression: python/test/unit/language/test_core.py (test_libdevice_rint)
// math.round (ties away from zero) diverges from math.roundeven (ties to even) at 2.5.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f32) -> f32 {
    %r = math.roundeven %x : f32
    tt.return %r : f32
  }

  tt.func public @tgt(%x: f32) -> f32 {
    %r = math.round %x : f32
    tt.return %r : f32
  }
}
