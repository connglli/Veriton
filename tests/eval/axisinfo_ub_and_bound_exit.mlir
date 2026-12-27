// Verify veriton-eval --check-axis-info exits 3 on UB and 2 on unroll bound
// instead of silently printing AXISINFO_CONCRETE_OK.
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --func=ub_fn %s); rc=$?; test "$rc" -eq 3 && echo "$out" | grep -q "DISAGREE_SRC_UB"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --unroll=2 --func=loop_fn %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_BOUND_HIT"'
module {
  tt.func public @ub_fn(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %r = arith.divsi %x, %c0 : i32
    tt.return %r : i32
  }
  tt.func public @loop_fn() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %r = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %c0) -> (i32) : i32 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }
}
