// Cross-check fastmath<nnan>/<ninf> poison on negf, absf, truncf between Z3 and APFloat.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @absf_nnan(%x: f16) -> f16 {
    %r = math.absf %x fastmath<nnan> : f16
    tt.return %r : f16
  }
  tt.func public @truncf_ninf(%x: f32) -> f16 {
    %r = arith.truncf %x fastmath<ninf> : f32 to f16
    tt.return %r : f16
  }
}
