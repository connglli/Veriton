// Sound: tt.clampf matches IEEE minimum(maximum(x, lo), hi) / minnum(maxnum(x, lo), hi)
// on signed zeros and inverted bounds.
module {
  tt.func public @src(%x: f16, %lo: f16, %hi: f16) -> f16 {
    %r = tt.clampf %x, %lo, %hi, propagateNan = all : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f16, %lo: f16, %hi: f16) -> f16 {
    %m = arith.maximumf %x, %lo : f16
    %r = arith.minimumf %m, %hi : f16
    tt.return %r : f16
  }
}
