// Upstream Triton regression: test/Triton/loop-peeling.mlir (@simple_loop_i32)
// Epilogue peeling must guard the peeled last iteration with (lb < ub); omitting
// the guard executes the epilogue on a 0-trip loop.
// ERROR: Value mismatch
module {
  tt.func public @src(%lb: i32, %ub: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res = scf.for %iv = %lb to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %iv : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @tgt(%lb: i32, %ub: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %nub = arith.subi %ub, %c1 : i32
    %loop = scf.for %iv = %lb to %nub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %iv : i32
      scf.yield %n : i32
    }
    %res = arith.addi %loop, %nub : i32
    tt.return %res : i32
  }
}
