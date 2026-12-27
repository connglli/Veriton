// Sound in IEEE-754 RNE: x + (-0.0) == x (including +0.0, -0.0, NaN, Inf).
module {
  tt.func public @src(%x: f32) -> f32 {
    %nz = arith.constant -0.0 : f32
    %r = arith.addf %x, %nz : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    tt.return %x : f32
  }
}
