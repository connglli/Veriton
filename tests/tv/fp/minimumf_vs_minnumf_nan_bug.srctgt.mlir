// minimumf propagates NaN whereas minnumf returns the non-NaN operand.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f16, %y: f16) -> f16 {
    %r = arith.minimumf %x, %y : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f16, %y: f16) -> f16 {
    %r = arith.minnumf %x, %y : f16
    tt.return %r : f16
  }
}
