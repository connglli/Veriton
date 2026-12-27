// Ported from Alive2: alive-tv/non-ub-exploitation/no-div-zero.srctgt.ll
// CHECK: Status: Always UB
// CHECK-NOT: Sample defined execution
module {
  tt.func public @main() -> i8 {
    %c2 = arith.constant 2 : i8
    %c0 = arith.constant 0 : i8
    %r = arith.divui %c2, %c0 : i8
    tt.return %r : i8
  }
}
