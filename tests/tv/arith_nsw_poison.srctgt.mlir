// Adding nsw to wrapping addi makes target more poisonous when %x = INT_MAX.
// ERROR: Target is more poisonous than source
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 overflow<nsw> : i32
    tt.return %r : i32
  }
}
