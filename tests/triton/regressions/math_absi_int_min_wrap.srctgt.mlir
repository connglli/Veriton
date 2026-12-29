// Upstream Triton regression: python/test/unit/language/test_core.py (test_abs)
// math.absi(INT_MIN) wraps to INT_MIN, whereas subi nsw 0, x yields poison on INT_MIN.
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: i32) -> i32 {
    %r = math.absi %x : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %lt = arith.cmpi slt, %x, %c0 : i32
    %neg = arith.subi %c0, %x overflow<nsw> : i32
    %r = arith.select %lt, %neg, %x : i32
    tt.return %r : i32
  }
}
