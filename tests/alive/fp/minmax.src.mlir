// Ported from Alive2: alive-tv/fp/minmax.srctgt.ll
// With fastmath<nsz>, either +0.0 or -0.0 may be returned for two zeros of opposite sign.
module {
  tt.func public @nsz_pos() -> f64 {
    %p0 = arith.constant 0.000000e+00 : f64
    %m0 = arith.constant -0.000000e+00 : f64
    %r = arith.minnumf %p0, %m0 fastmath<nsz> : f64
    tt.return %r : f64
  }
  tt.func public @nsz_neg() -> f64 {
    %p0 = arith.constant 0.000000e+00 : f64
    %m0 = arith.constant -0.000000e+00 : f64
    %r = arith.maximumf %p0, %m0 fastmath<nsz> : f64
    tt.return %r : f64
  }
}
