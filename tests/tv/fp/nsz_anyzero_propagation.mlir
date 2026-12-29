// Verifies fastmath<nsz> anyZero propagation in Eval (no --concrete-precheck false positive)
// and sign-observable nsz bailout in SMT (math.rsqrt on nsz zero).
// RUN: %veriton-tv --concrete-precheck %s | grep -q "Transformation seems to be correct!"
// RUN: not %veriton-tv --passes=canonicalize --func=rsqrt_nsz_sign_obs %s | grep -q "fastmath_nsz_sign_observable"
module {
  tt.func public @src(%x: f16) -> (f32, f16, f16, f16) {
    %z = arith.constant 0.0 : f16
    %one = arith.constant 1.0 : f16
    %a = arith.subf %z, %x fastmath<nsz> : f16
    %e = arith.extf %a : f16 to f32
    %fl = math.floor %a : f16
    %sq = math.sqrt %a : f16
    %dv = tt.precise_divf %a, %one : f16
    tt.return %e, %fl, %sq, %dv : f32, f16, f16, f16
  }

  tt.func public @tgt(%x: f16) -> (f32, f16, f16, f16) {
    %one = arith.constant 1.0 : f16
    %a = arith.negf %x : f16
    %e = arith.extf %a : f16 to f32
    %fl = math.floor %a : f16
    %sq = math.sqrt %a : f16
    %dv = tt.precise_divf %a, %one : f16
    tt.return %e, %fl, %sq, %dv : f32, f16, f16, f16
  }

  tt.func public @rsqrt_nsz_sign_obs(%x: f32) -> f32 {
    %z = arith.subf %x, %x fastmath<nsz> : f32
    %r = math.rsqrt %z : f32
    tt.return %r : f32
  }
}
