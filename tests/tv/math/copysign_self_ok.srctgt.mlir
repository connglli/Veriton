// Sound: copysign(x, x) == x.
module {
  tt.func public @src(%x: f16) -> f16 {
    %r = math.copysign %x, %x : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f16) -> f16 {
    tt.return %x : f16
  }
}
