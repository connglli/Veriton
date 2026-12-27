// Sound: f16 -> f32 -> f16 is lossless for all f16 values.
module {
  tt.func public @src(%x: f16) -> f16 {
    tt.return %x : f16
  }
  tt.func public @tgt(%x: f16) -> f16 {
    %e = arith.extf %x : f16 to f32
    %r = arith.truncf %e : f32 to f16
    tt.return %r : f16
  }
}
