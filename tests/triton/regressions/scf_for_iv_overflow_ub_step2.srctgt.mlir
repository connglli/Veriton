// Upstream Triton regression: increasing loop step from 1 to 2 can cause IV increment overflow UB when ub == INT_MAX.
// TEST-ARGS: --unroll=4
// ERROR: Source is more defined than target
module {
  tt.func public @src(%lb: i32, %ub: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c0 = arith.constant 0 : i32
    %r = scf.for %i = %lb to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %i : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }

  tt.func public @tgt(%lb: i32, %ub: i32) -> i32 {
    %c2 = arith.constant 2 : i32
    %c0 = arith.constant 0 : i32
    %r = scf.for %i = %lb to %ub step %c2 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %i : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }
}
