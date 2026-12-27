// Ported from Alive2: alive-tv/attrs/noundef-refinement.srctgt.ll
// TEST-ARGS: --allow-poison-input
// Dropping noundef on parameter is a valid refinement.
module {
  tt.func public @src(%x: i8) -> i1 {
    %nd = arith.cmpi eq, %x, %x : i8
    llvm.intr.assume %nd : i1
    %t = arith.trunci %x : i8 to i1
    tt.return %t : i1
  }
  tt.func public @tgt(%x: i8) -> i1 {
    %t = arith.trunci %x : i8 to i1
    tt.return %t : i1
  }
}
