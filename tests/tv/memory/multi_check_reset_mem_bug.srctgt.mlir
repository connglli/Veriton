// Unsound: exercises scope-0 Z3Solver::reset() across UB (pass), Return (pass), and Memory (fail) checks.
// ERROR: Mismatch in global memory
// EXPECT-EVAL: CONFIRMED_MEM
module {
  tt.func public @src(%p: !tt.ptr<i32>, %x: i32, %y: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %nz = arith.cmpi ne, %y, %c0 : i32
    llvm.intr.assume %nz : i1
    %q = arith.divui %x, %y : i32
    tt.store %p, %q : !tt.ptr<i32>
    %s = arith.addi %q, %c0 : i32
    tt.return %s : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %x: i32, %y: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %nz = arith.cmpi ne, %y, %c0 : i32
    llvm.intr.assume %nz : i1
    %q = arith.divui %x, %y : i32
    %q1 = arith.addi %q, %c1 : i32
    tt.store %p, %q1 : !tt.ptr<i32>
    tt.return %q : i32
  }
}
