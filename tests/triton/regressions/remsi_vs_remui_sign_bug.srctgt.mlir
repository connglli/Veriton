// Upstream Triton regression: python/test/unit/language/test_core.py (test_bin_op %)
// Replacing signed arith.remsi with unsigned arith.remui miscompiles negative dividends.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: i32) -> i32 {
    %c7 = arith.constant 7 : i32
    %r = arith.remsi %a, %c7 : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%a: i32) -> i32 {
    %c7 = arith.constant 7 : i32
    %r = arith.remui %a, %c7 : i32
    tt.return %r : i32
  }
}
