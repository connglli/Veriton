// Ported from Alive2: alive-tv/fp/select-nnan.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: f64) -> f64 {
    %c0 = arith.constant 0.000000e+00 : f64
    %lezero = arith.cmpf ole, %x, %c0 fastmath<nnan> : f64
    %negx = arith.subf %c0, %x fastmath<nnan> : f64
    %fabs = arith.select %lezero, %negx, %x : f64
    tt.return %fabs : f64
  }
  tt.func public @tgt(%x: f64) -> f64 {
    %fabs = math.absf %x fastmath<nnan> : f64
    tt.return %fabs : f64
  }
}
