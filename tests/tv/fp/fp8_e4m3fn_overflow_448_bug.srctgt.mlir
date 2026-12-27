// Replacing RTNE with RTZ on f32 -> f8E4M3FN is unsound (e.g. finite overflow
// > 464.0 produces NaN under RTNE vs 448.0 under RTZ). Verify Z3 counterexample
// is independently confirmed by zero-Z3 veriton-eval!
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func @src(%x: f32) -> f8E4M3FN {
    %r = tt.fp_to_fp %x, rounding = rtne : f32 -> f8E4M3FN
    tt.return %r : f8E4M3FN
  }

  tt.func @tgt(%x: f32) -> f8E4M3FN {
    %r = tt.fp_to_fp %x, rounding = rtz : f32 -> f8E4M3FN
    tt.return %r : f8E4M3FN
  }
}
