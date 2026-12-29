// Verify math.copysign produces rawBits when trackFPRawBits is active even if
// neither operand has rawBits yet, preserving the negative sign bit of NaN
// into a downstream math.copysign.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func public @src(%x: f32, %y: f32) -> f32 {
    %one = arith.constant 1.0 : f32
    %neg = arith.constant -1.0 : f32
    %q = arith.divf %x, %y : f32
    %signed_q = math.copysign %q, %neg : f32
    %r = math.copysign %one, %signed_q : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32, %y: f32) -> f32 {
    %one = arith.constant 1.0 : f32
    %neg = arith.constant -1.0 : f32
    %q = arith.divf %x, %y : f32
    %isnan = arith.cmpf uno, %q, %q : f32
    %signed_q = math.copysign %q, %neg : f32
    %r0 = math.copysign %one, %signed_q : f32
    %r = arith.select %isnan, %one, %r0 : f32
    tt.return %r : f32
  }
}
