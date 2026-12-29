// Upstream Triton regression: python/test/unit/language/test_standard.py (test_cdiv unsigned)
// Lowering ceildivui(x, d) to (x + d - 1) / d overflows uint32 when x is near UINT_MAX.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i32) -> i32 {
    %c8 = arith.constant 8 : i32
    %r = arith.ceildivui %x, %c8 : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %c7 = arith.constant 7 : i32
    %c8 = arith.constant 8 : i32
    %s = arith.addi %x, %c7 : i32
    %r = arith.divui %s, %c8 : i32
    tt.return %r : i32
  }
}
