// Logical right shift differs from arithmetic right shift on negative signed inputs.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.shrsi %x, %c1 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.shrui %x, %c1 : i32
    tt.return %r : i32
  }
}
