// Ported from Alive2: alive-tv/fp/minmax-fail.srctgt.ll
module {
  tt.func public @zero_min() -> f64 {
    %p0 = arith.constant 0.000000e+00 : f64
    tt.return %p0 : f64
  }
  tt.func public @zero_max() -> f64 {
    %m0 = arith.constant -0.000000e+00 : f64
    tt.return %m0 : f64
  }
  tt.func public @nsz_num() -> f64 {
    %m0 = arith.constant -0.000000e+00 : f64
    tt.return %m0 : f64
  }
  tt.func public @nsz_imum() -> f64 {
    %m0 = arith.constant -0.000000e+00 : f64
    tt.return %m0 : f64
  }
  tt.func public @qnan() -> f64 {
    %qnan = arith.constant 0x7FF8000000000000 : f64
    tt.return %qnan : f64
  }
  tt.func public @snan() -> f64 {
    %qnan = arith.constant 0x7FF8000000000000 : f64
    tt.return %qnan : f64
  }
}
