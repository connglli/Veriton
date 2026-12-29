// Upstream Triton regression: python/test/unit/language/test_core.py (test_for_loop_operand_signedness)
// Sign-extending an unsigned lower bound instead of zero-extending shifts the loop starting index.
// TEST-ARGS: --unroll=4
// ERROR: Value mismatch
module {
  tt.func public @src(%lo_u16: i16) -> i32 {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c0 = arith.constant 0 : i32
    %lo = arith.extui %lo_u16 : i16 to i32
    %hi = arith.addi %lo, %c2 : i32
    %res = scf.for %i = %lo to %hi step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %i : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @tgt(%lo_u16: i16) -> i32 {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c0 = arith.constant 0 : i32
    %lo = arith.extsi %lo_u16 : i16 to i32
    %hi = arith.addi %lo, %c2 : i32
    %res = scf.for %i = %lo to %hi step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %i : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }
}
