// Unsound: x - x != 0.0 when x is NaN or +/-Inf.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f32) -> f32 {
    %r = arith.subf %x, %x : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    %z = arith.constant 0.0 : f32
    tt.return %z : f32
  }
}
