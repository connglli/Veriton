// Cross-check tt.assert, llvm.intr.assume, and poison branch UB under --allow-poison-input.
// TEST-ARGS: --allow-poison-input --check-ub
// CHECK: Status: UB reachable
module {
  tt.func public @branch_poison(%c: i1, %x: i16) -> i16 {
    tt.assert %c, "cond must hold" : i1
    %c0 = arith.constant 0 : i16
    %nz = arith.cmpi ne, %x, %c0 : i16
    llvm.intr.assume %nz : i1
    %r = arith.addi %x, %x : i16
    tt.return %r : i16
  }
}
