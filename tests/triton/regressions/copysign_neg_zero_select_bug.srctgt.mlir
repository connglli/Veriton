// Upstream Triton regression: math.copysign inspects the sign bit of -0.0.
// Lowering copysign(x, y) to select(y < 0.0, -abs(x), abs(x)) miscompiles y = -0.0.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f32, %y: f32) -> f32 {
    %r = math.copysign %x, %y : f32
    tt.return %r : f32
  }

  tt.func public @tgt(%x: f32, %y: f32) -> f32 {
    %z = arith.constant 0.0 : f32
    %ax = math.absf %x : f32
    %nax = arith.negf %ax : f32
    %lt = arith.cmpf olt, %y, %z : f32
    %r = arith.select %lt, %nax, %ax : f32
    tt.return %r : f32
  }
}
