// Sound: math.sqrt matches tt.precise_sqrt.
module {
  tt.func public @src(%x: f16) -> f16 {
    %r = math.sqrt %x : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f16) -> f16 {
    %r = tt.precise_sqrt %x : f16
    tt.return %r : f16
  }
}
