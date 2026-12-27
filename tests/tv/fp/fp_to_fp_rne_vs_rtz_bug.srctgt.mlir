// tt.fp_to_fp RNE vs RTZ differ on f32 -> f16 rounding.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f32) -> f16 {
    %r = tt.fp_to_fp %x, rounding = rtne : f32 -> f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f32) -> f16 {
    %r = tt.fp_to_fp %x, rounding = rtz : f32 -> f16
    tt.return %r : f16
  }
}
