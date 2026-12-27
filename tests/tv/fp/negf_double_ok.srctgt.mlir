// Sound: --x == x for all IEEE-754 floats (including -0.0 and NaN).
module {
  tt.func public @src(%x: f32) -> f32 {
    %n1 = arith.negf %x : f32
    %n2 = arith.negf %n1 : f32
    tt.return %n2 : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    tt.return %x : f32
  }
}
