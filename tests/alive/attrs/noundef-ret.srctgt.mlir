// Ported from Alive2: alive-tv/attrs/noundef-ret.srctgt.ll
// Returning poison with noundef return triggers UB, so unreachable refines it.
module {
  tt.func public @src() -> i32 {
    %p = ub.poison : i32
    %nd = arith.cmpi eq, %p, %p : i32
    llvm.intr.assume %nd : i1
    tt.return %p : i32
  }
  tt.func public @tgt() -> i32 {
    %f = arith.constant false
    llvm.intr.assume %f : i1
    %p = ub.poison : i32
    tt.return %p : i32
  }
}
