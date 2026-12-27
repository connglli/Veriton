// Ported from Alive2: alive-tv/attrs/noundef-ret4.srctgt.ll
// Returning nsw-overflow poison with noundef return triggers UB.
module {
  tt.func public @src() -> i32 {
    %max = arith.constant 2147483647 : i32
    %c1 = arith.constant 1 : i32
    %a = arith.addi %max, %c1 overflow<nsw> : i32
    %nd = arith.cmpi eq, %a, %a : i32
    llvm.intr.assume %nd : i1
    tt.return %a : i32
  }
  tt.func public @tgt() -> i32 {
    %f = arith.constant false
    llvm.intr.assume %f : i1
    %p = ub.poison : i32
    tt.return %p : i32
  }
}
