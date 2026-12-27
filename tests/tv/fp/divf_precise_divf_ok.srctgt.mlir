// Sound: IEEE arith.divf matches tt.precise_divf.
module {
  tt.func public @src(%a: f16, %b: f16) -> f16 {
    %r = arith.divf %a, %b : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%a: f16, %b: f16) -> f16 {
    %r = tt.precise_divf %a, %b : f16
    tt.return %r : f16
  }
}
