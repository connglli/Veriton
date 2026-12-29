// Upstream Triton regression: python/test/unit/language/test_core.py (test_umulhi)
// Computing high-half product via signed extension diverges from tt.mulhiui when top bit is set.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i32, %y: i32) -> i32 {
    %r = tt.mulhiui %x, %y : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i32, %y: i32) -> i32 {
    %xs = arith.extsi %x : i32 to i64
    %ys = arith.extsi %y : i32 to i64
    %p = arith.muli %xs, %ys : i64
    %c32 = arith.constant 32 : i64
    %hi = arith.shrui %p, %c32 : i64
    %r = arith.trunci %hi : i64 to i32
    tt.return %r : i32
  }
}
