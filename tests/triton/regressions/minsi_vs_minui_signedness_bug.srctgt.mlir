// Upstream Triton regression: python/test/unit/language/test_standard.py (test_argminmax_two_phase uint32)
// Replacing unsigned arith.minui with signed arith.minsi misorders negative vs large unsigned ints.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: i32, %b: i32) -> i32 {
    %r = arith.minui %a, %b : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%a: i32, %b: i32) -> i32 {
    %r = arith.minsi %a, %b : i32
    tt.return %r : i32
  }
}
