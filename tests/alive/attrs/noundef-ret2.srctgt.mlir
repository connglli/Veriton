// Ported from Alive2: alive-tv/attrs/noundef-ret2.srctgt.ll
// ERROR: Source is more defined than target
// Returning 0 with noundef return is defined, not UB.
module {
  tt.func public @src() -> i32 {
    %z = arith.constant 0 : i32
    %nd = arith.cmpi eq, %z, %z : i32
    llvm.intr.assume %nd : i1
    tt.return %z : i32
  }
  tt.func public @tgt() -> i32 {
    %f = arith.constant false
    llvm.intr.assume %f : i1
    %p = ub.poison : i32
    tt.return %p : i32
  }
}
