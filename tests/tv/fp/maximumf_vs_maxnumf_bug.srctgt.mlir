// maximumf propagates NaN whereas maxnumf ignores NaN.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f16, %y: f16) -> f16 {
    %r = arith.maximumf %x, %y : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f16, %y: f16) -> f16 {
    %r = arith.maxnumf %x, %y : f16
    tt.return %r : f16
  }
}
