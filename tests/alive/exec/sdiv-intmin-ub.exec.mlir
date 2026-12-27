// Ported from Alive2: alive-tv/non-ub-exploitation/no-div-zero.srctgt.ll
// TEST-ARGS: --arg=0=-128 --check-ub
// CHECK: Status: UB reachable
module {
  tt.func public @main(%a: i8, %b: i8) -> i8 {
    %q = arith.divsi %a, %b : i8
    tt.return %q : i8
  }
}
