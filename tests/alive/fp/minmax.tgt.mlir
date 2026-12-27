// Ported from Alive2: alive-tv/fp/minmax.srctgt.ll
module {
  tt.func public @nsz_pos() -> f64 {
    %p0 = arith.constant 0.000000e+00 : f64
    tt.return %p0 : f64
  }
  tt.func public @nsz_neg() -> f64 {
    %m0 = arith.constant -0.000000e+00 : f64
    tt.return %m0 : f64
  }
}
