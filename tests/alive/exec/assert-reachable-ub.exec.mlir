// Ported from Alive2: alive-tv/assume/assert.srctgt.ll
// TEST-ARGS: --check-ub
// CHECK: Status: UB reachable
module {
  tt.func public @main(%a: i16, %b: i16) {
    %c = arith.cmpi eq, %a, %b : i16
    tt.assert %c, "must be equal" : i1
    tt.return
  }
}
