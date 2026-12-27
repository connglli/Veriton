// Ported from Alive2: alive-tv/fp/minmax-fail.srctgt.ll
// ERROR: Value mismatch
// CHECK-NOT: Transformation seems to be correct!
module {
  tt.func public @zero_min() -> f64 {
    %p0 = arith.constant 0.000000e+00 : f64
    %m0 = arith.constant -0.000000e+00 : f64
    %r = arith.minnumf %p0, %m0 : f64
    tt.return %r : f64
  }
  tt.func public @zero_max() -> f64 {
    %p0 = arith.constant 0.000000e+00 : f64
    %m0 = arith.constant -0.000000e+00 : f64
    %r = arith.maxnumf %p0, %m0 : f64
    tt.return %r : f64
  }
  tt.func public @nsz_num() -> f64 {
    %p0 = arith.constant 0.000000e+00 : f64
    %r = arith.minnumf %p0, %p0 fastmath<nsz> : f64
    tt.return %r : f64
  }
  tt.func public @nsz_imum() -> f64 {
    %p0 = arith.constant 0.000000e+00 : f64
    %r = arith.minimumf %p0, %p0 fastmath<nsz> : f64
    tt.return %r : f64
  }
  tt.func public @qnan() -> f64 {
    %qnan = arith.constant 0x7FF8000000000000 : f64
    %c1 = arith.constant 1.000000e+00 : f64
    %r = arith.minnumf %qnan, %c1 : f64
    tt.return %r : f64
  }
  tt.func public @snan() -> f64 {
    %snan = arith.constant 0x7FF0000000000001 : f64
    %c1 = arith.constant 1.000000e+00 : f64
    %r = arith.minnumf %snan, %c1 : f64
    tt.return %r : f64
  }
}
