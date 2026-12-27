// Adding nsw to shli introduces poison when sign bit changes.
// ERROR: Target is more poisonous than source
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: i8) -> i8 {
    %c1 = arith.constant 1 : i8
    %r = arith.shli %x, %c1 : i8
    tt.return %r : i8
  }
  tt.func public @tgt(%x: i8) -> i8 {
    %c1 = arith.constant 1 : i8
    %r = arith.shli %x, %c1 overflow<nsw> : i8
    tt.return %r : i8
  }
}
