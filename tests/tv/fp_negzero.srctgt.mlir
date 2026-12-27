// IEEE-754 signed zero: (-0.0) + (+0.0) == +0.0 != -0.0
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f32) -> f32 {
    %p0 = arith.constant 0.0 : f32
    %r = arith.addf %x, %p0 : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    tt.return %x : f32
  }
}
