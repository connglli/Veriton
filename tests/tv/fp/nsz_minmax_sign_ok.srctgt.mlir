// With fastmath<nsz>, minimumf(%x, +0.0) allows either sign whenever the
// result is zero (including when %x > 0), so replacing +0.0 with -0.0 is valid.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --concrete-precheck %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @src(%x: f32) -> f32 {
    %p0 = arith.constant 0.0 : f32
    %r = arith.minimumf %x, %p0 fastmath<nsz> : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    %m0 = arith.constant -0.0 : f32
    %r = arith.minimumf %x, %m0 : f32
    tt.return %r : f32
  }
}
