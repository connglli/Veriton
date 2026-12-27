// Ported from Alive2: alive-tv/unreachable-1.src.ll
// CHECK: Status: Always UB
// CHECK-NOT: Sample defined execution
module {
  tt.func public @main() -> i32 {
    %false = arith.constant false
    llvm.intr.assume %false : i1
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
