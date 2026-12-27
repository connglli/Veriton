// Ported from Alive2: alive-tv/easy-1.srctgt.ll
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @main(%a: i8, %b: i8) -> i8 {
    %x = arith.addi %a, %b overflow<nsw> : i8
    tt.return %x : i8
  }
}
