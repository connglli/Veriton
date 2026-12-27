// Converting negative float to unsigned int produces poison.
// ERROR: Target is more poisonous than source
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src() -> i8 {
    %c = arith.constant 0 : i8
    tt.return %c : i8
  }
  tt.func public @tgt() -> i8 {
    %f = arith.constant -1.0 : f16
    %r = arith.fptoui %f : f16 to i8
    tt.return %r : i8
  }
}
