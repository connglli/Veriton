// Upstream Triton regression: python/test/unit/language/test_core.py (test_for_loop_operand_signedness)
// Sign-extending a uint8 upper bound (e.g. 200) instead of zero-extending yields 0 iterations.
// TEST-ARGS: --unroll=4
// ERROR: Value mismatch
module {
  tt.func public @src(%ub_u8: i8) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %ub = arith.extui %ub_u8 : i8 to i32
    %lim = arith.minsi %ub, %c4 : i32
    %res = scf.for %i = %c0 to %lim step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @tgt(%ub_u8: i8) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %ub = arith.extsi %ub_u8 : i8 to i32
    %lim = arith.minsi %ub, %c4 : i32
    %res = scf.for %i = %c0 to %lim step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }
}
