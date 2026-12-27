// Sound: absf(absf(x)) == absf(x).
module {
  tt.func public @src(%x: f16) -> f16 {
    %a = math.absf %x : f16
    %b = math.absf %a : f16
    tt.return %b : f16
  }
  tt.func public @tgt(%x: f16) -> f16 {
    %a = math.absf %x : f16
    tt.return %a : f16
  }
}
