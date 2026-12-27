// Ported from Alive2: alive-tv/attrs/noundef-ret3.srctgt.ll
// TEST-ARGS: --allow-poison-input
// ERROR: Source is more defined than target
// Returning %x with noundef return is defined for non-poison %x.
module {
  tt.func public @src(%x: i32) -> i32 {
    %nd = arith.cmpi eq, %x, %x : i32
    llvm.intr.assume %nd : i1
    tt.return %x : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %f = arith.constant false
    llvm.intr.assume %f : i1
    %p = ub.poison : i32
    tt.return %p : i32
  }
}
