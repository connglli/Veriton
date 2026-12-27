// Cross-check bounded loop (scf.for + scf.while) defined execution and reachable UB.
// TEST-ARGS: --unroll=6 --check-ub
// CHECK: Status: UB reachable
module {
  tt.func public @loop_cond_ub(%n: i8, %d: i8) -> i8 {
    %c0 = arith.constant 0 : i8
    %c1 = arith.constant 1 : i8
    %c3 = arith.constant 3 : i8
    %ub = arith.minui %n, %c3 : i8
    %res = scf.for %i = %c0 to %ub step %c1 iter_args(%acc = %c0) -> (i8) : i8 {
      %q = arith.divui %i, %d : i8
      %nxt = arith.addi %acc, %q : i8
      scf.yield %nxt : i8
    }
    tt.return %res : i8
  }
}
