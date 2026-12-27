// Ported from Alive2: alive-tv/fp/fabs-fmf.srctgt.ll
// math.absf with fastmath<nnan> on NaN produces poison, so target returning poison refines source.
module {
  tt.func public @src() -> f32 {
    %c0 = arith.constant 0.000000e+00 : f32
    %nan = arith.divf %c0, %c0 : f32
    %f1 = math.absf %nan fastmath<nnan> : f32
    tt.return %f1 : f32
  }
  tt.func public @tgt() -> f32 {
    %p = ub.poison : f32
    tt.return %p : f32
  }
}
