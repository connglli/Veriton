// Upstream Triton regression: test/TritonGPU/amd/amd-fold-true-cmpi.mlir
// Strengthening an llvm.intr.assume predicate introduces UB on inputs that satisfied src.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %ge = arith.cmpi sge, %x, %c0 : i32
    llvm.intr.assume %ge : i1
    tt.return %x : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %gt = arith.cmpi sgt, %x, %c0 : i32
    llvm.intr.assume %gt : i1
    tt.return %x : i32
  }
}
