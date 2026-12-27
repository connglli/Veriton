// Unsound: constant-amount shrsi sign-extends negative numbers and must not match shrui.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: i32) -> i32 {
    %c4 = arith.constant 4 : i32
    %r = arith.shrsi %x, %c4 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %c4 = arith.constant 4 : i32
    %r = arith.shrui %x, %c4 : i32
    tt.return %r : i32
  }
}
