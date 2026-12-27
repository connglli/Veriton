// tt.clampf propagateNan=all vs none differ on NaN inputs.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f16) -> f16 {
    %lo = arith.constant 0.0 : f16
    %hi = arith.constant 1.0 : f16
    %r = tt.clampf %x, %lo, %hi, propagateNan = all : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f16) -> f16 {
    %lo = arith.constant 0.0 : f16
    %hi = arith.constant 1.0 : f16
    %r = tt.clampf %x, %lo, %hi, propagateNan = none : f16
    tt.return %r : f16
  }
}
