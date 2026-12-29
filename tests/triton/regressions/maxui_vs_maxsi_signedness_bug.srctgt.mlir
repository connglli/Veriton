// Upstream Triton regression: python/test/unit/language/test_standard.py (test_argminmax_two_phase uint64)
// Replacing unsigned arith.maxui with signed arith.maxsi miscompiles values >= 2^63.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: i64, %b: i64) -> i64 {
    %r = arith.maxui %a, %b : i64
    tt.return %r : i64
  }

  tt.func public @tgt(%a: i64, %b: i64) -> i64 {
    %r = arith.maxsi %a, %b : i64
    tt.return %r : i64
  }
}
