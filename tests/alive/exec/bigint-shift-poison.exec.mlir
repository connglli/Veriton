// Ported from Alive2: alive-tv/bigint.srctgt.ll
// TEST-ARGS: --check-poison
// SKIP-EVAL-CROSSCHECK
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @main() -> i256 {
    %c2 = arith.constant 2 : i256
    %sh = arith.constant 18446744073709551617 : i256
    %r = arith.shrui %c2, %sh : i256
    tt.return %r : i256
  }
}
