// Sound: pure UF modeling proves exp(x + 0) == exp(x).
module {
  tt.func public @src(%x: f32) -> f32 {
    %nz = arith.constant -0.0 : f32
    %y = arith.addf %x, %nz : f32
    %r = math.exp %y : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    %r = math.exp %x : f32
    tt.return %r : f32
  }
}
