// Adding nsw to subi introduces poison at INT_MIN - 1.
// ERROR: Target is more poisonous than source
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%a: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.subi %a, %c1 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%a: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.subi %a, %c1 overflow<nsw> : i32
    tt.return %r : i32
  }
}
