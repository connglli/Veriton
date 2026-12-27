// Sound: fastmath<nsz> permits either sign of zero on addf/minimumf in both veriton-tv and veriton-eval.
module {
  tt.func public @src(%x: f32) -> f32 {
    %nz = arith.constant -0.0 : f32
    %r = arith.addf %x, %nz fastmath<nsz> : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    %pz = arith.constant 0.0 : f32
    %r = arith.addf %x, %pz : f32
    tt.return %r : f32
  }
}
