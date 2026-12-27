// Cross-check math ops (ctlz, cttz, ctpop, absi, fma, copysign, floor, roundeven).
// TEST-ARGS: --check-ub --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: unreachable
module {
  tt.func public @int_math(%x: i16) -> (i16, i16, i16, i16) {
    %a = math.ctlz %x : i16
    %b = math.cttz %x : i16
    %c = math.ctpop %x : i16
    %d = math.absi %x : i16
    tt.return %a, %b, %c, %d : i16, i16, i16, i16
  }
  tt.func public @fp_math(%a: f16, %b: f16, %c: f16) -> (f16, f16, f16) {
    %f = math.fma %a, %b, %c : f16
    %cs = math.copysign %f, %b : f16
    %fl = math.floor %cs : f16
    tt.return %f, %cs, %fl : f16, f16, f16
  }
}
