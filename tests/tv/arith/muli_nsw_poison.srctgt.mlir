// Adding nsw to muli introduces poison on signed overflow.
// ERROR: Target is more poisonous than source
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%a: i16) -> i16 {
    %c2 = arith.constant 2 : i16
    %r = arith.muli %a, %c2 : i16
    tt.return %r : i16
  }
  tt.func public @tgt(%a: i16) -> i16 {
    %c2 = arith.constant 2 : i16
    %r = arith.muli %a, %c2 overflow<nsw> : i16
    tt.return %r : i16
  }
}
