// Upstream Triton regression: test/Triton/loop-unroll.mlir (@add_kernel_unroll)
// Unrolling a loop by factor 2 without a remainder loop drops the final odd iteration.
// ERROR: Value mismatch
module {
  tt.func public @src(%ub: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res = scf.for %iv = %c0 to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @tgt(%ub: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %rem = arith.remsi %ub, %c2 : i32
    %even_ub = arith.subi %ub, %rem : i32
    %res = scf.for %iv = %c0 to %even_ub step %c2 iter_args(%acc = %c0) -> (i32) : i32 {
      %n1 = arith.addi %acc, %c1 : i32
      %n2 = arith.addi %n1, %c1 : i32
      scf.yield %n2 : i32
    }
    tt.return %res : i32
  }
}
