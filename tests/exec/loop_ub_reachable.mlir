// RUN: not %veriton-exec --unroll=6 --check-ub %s | grep -q "Status: UB reachable"
// RUN: %veriton-exec --unroll=6 --arg=0=1 --check-ub %s | grep -q "Status: UB-free"
module {
  tt.func public @loop_div(%d: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %r = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %q = arith.divui %i, %d : i32
      %n = arith.addi %acc, %q : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }
}
