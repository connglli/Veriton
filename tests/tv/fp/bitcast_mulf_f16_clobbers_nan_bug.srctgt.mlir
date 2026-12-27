// Unsound: mulf(%x, 1.0) on f16 canonicalizes NaN payloads, so bitcast(mulf(%x, 1.0)) != bitcast(%x).
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f16) -> i16 {
    %one = arith.constant 1.0 : f16
    %m = arith.mulf %x, %one : f16
    %b = arith.bitcast %m : f16 to i16
    tt.return %b : i16
  }
  tt.func public @tgt(%x: f16) -> i16 {
    %b = arith.bitcast %x : f16 to i16
    tt.return %b : i16
  }
}
