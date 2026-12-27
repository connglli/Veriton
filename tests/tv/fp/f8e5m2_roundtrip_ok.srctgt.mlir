// Sound: f8E5M2 -> f16 -> f8E5M2 is lossless.
module {
  tt.func public @src(%x: f8E5M2) -> f8E5M2 {
    tt.return %x : f8E5M2
  }
  tt.func public @tgt(%x: f8E5M2) -> f8E5M2 {
    %e = tt.fp_to_fp %x : f8E5M2 -> f16
    %r = tt.fp_to_fp %e, rounding = rtne : f16 -> f8E5M2
    tt.return %r : f8E5M2
  }
}
