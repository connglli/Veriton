// RUN: not %veriton-exec --check-ub %s | grep -q "Status: UB reachable"
// RUN: %veriton-exec --arg=0=1 --check-ub %s | grep -q "Status: UB-free"
module {
  tt.func public @check_assume(%c: i1) -> i32 {
    llvm.intr.assume %c : i1
    %z = arith.constant 42 : i32
    tt.return %z : i32
  }
}
