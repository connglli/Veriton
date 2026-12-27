// Truncating f32 -> bf16 -> f32 loses low mantissa bits.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f32) -> f32 {
    tt.return %x : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    %b = arith.truncf %x : f32 to bf16
    %r = arith.extf %b : bf16 to f32
    tt.return %r : f32
  }
}
