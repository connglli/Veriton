// Verifies that static loops exceeding --unroll return UNKNOWN instead of vacuous Correct
// in both veriton-tv and --check-axis-info.
// RUN: not %veriton-tv --unroll=4 %s | grep -q "All defined executions exceed unroll bound"
// RUN: not %veriton-tv --unroll=4 --check-axis-info --func=src %s | grep -q "All defined executions exceed unroll bound"
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %r = scf.for %i = %c0 to %c16 step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %i : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }

  tt.func public @tgt() -> i32 {
    %c999 = arith.constant 999 : i32
    tt.return %c999 : i32
  }
}
