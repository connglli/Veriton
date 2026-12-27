// ceildivsi and floordivsi disagree when remainder != 0.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: i16) -> i16 {
    %c3 = arith.constant 3 : i16
    %r = arith.ceildivsi %x, %c3 : i16
    tt.return %r : i16
  }
  tt.func public @tgt(%x: i16) -> i16 {
    %c3 = arith.constant 3 : i16
    %r = arith.floordivsi %x, %c3 : i16
    tt.return %r : i16
  }
}
