// Fused multiply-add differs from separate mul + add due to single vs double rounding.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%a: f16, %b: f16, %c: f16) -> f16 {
    %r = math.fma %a, %b, %c : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%a: f16, %b: f16, %c: f16) -> f16 {
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    tt.return %r : f16
  }
}
