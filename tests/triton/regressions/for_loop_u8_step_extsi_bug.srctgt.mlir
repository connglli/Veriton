// Upstream Triton regression: python/test/unit/language/test_core.py (test_for_loop_operand_signedness)
// Sign-extending a uint8 loop step (128) yields negative step -128 (scf.for UB).
// TEST-ARGS: --unroll=4
// ERROR: Source is more defined than target
module {
  tt.func public @src(%step_u8: i8) -> i32 {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.extui %step_u8 : i8 to i32
    %res = scf.for %i = %c0 to %c256 step %step iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @tgt(%step_u8: i8) -> i32 {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.extsi %step_u8 : i8 to i32
    %res = scf.for %i = %c0 to %c256 step %step iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }
}
