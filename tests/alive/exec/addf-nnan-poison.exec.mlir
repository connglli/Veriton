// Ported from Alive2: alive-tv/fp/select-nnan.srctgt.ll
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @main(%a: f16, %b: f16) -> f16 {
    %r = arith.addf %a, %b fastmath<nnan> : f16
    tt.return %r : f16
  }
}
