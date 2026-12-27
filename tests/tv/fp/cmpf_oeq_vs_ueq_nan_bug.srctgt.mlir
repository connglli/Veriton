// cmpf oeq is false on NaN whereas cmpf ueq is true on NaN.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f16, %y: f16) -> i1 {
    %r = arith.cmpf oeq, %x, %y : f16
    tt.return %r : i1
  }
  tt.func public @tgt(%x: f16, %y: f16) -> i1 {
    %r = arith.cmpf ueq, %x, %y : f16
    tt.return %r : i1
  }
}
