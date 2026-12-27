// Verify math.copysign enables rawBits tracking even without bitcasts or FP
// stores, so copysign(1.0, -NaN) preserves the negative sign bit (-1.0).
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func @src(%x: f32) -> f32 {
    %one = arith.constant 1.0 : f32
    %r = math.copysign %one, %x : f32
    tt.return %r : f32
  }
  tt.func @tgt(%x: f32) -> f32 {
    %one = arith.constant 1.0 : f32
    %isnan = arith.cmpf uno, %x, %x : f32
    %r0 = math.copysign %one, %x : f32
    %r = arith.select %isnan, %one, %r0 : f32
    tt.return %r : f32
  }
}
