// Cross-check veriton-exec <-> veriton-eval on fastmath<nnan/ninf> across cmpf, fma, sqrt, floor, copysign.
// CHECK: Return poison: reachable
module {
  tt.func public @cmpf_nnan(%x: f16) -> i1 {
    %r = arith.cmpf oeq, %x, %x fastmath<nnan> : f16
    tt.return %r : i1
  }
  tt.func public @fma_rtz_ninf(%a: f16, %b: f16, %c: f16) -> f16 {
    %r = math.fma %a, %b, %c fastmath<ninf> : f16
    tt.return %r : f16
  }
  tt.func public @copysign_nnan(%a: f16, %b: f16) -> f16 {
    %r = math.copysign %a, %b fastmath<nnan> : f16
    tt.return %r : f16
  }
}
