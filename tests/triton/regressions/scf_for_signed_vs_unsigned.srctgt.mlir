// Upstream Triton regression: signed vs unsigned scf.for bounds
// Lowering a signed scf.for to an unsigned scf.for miscompiles when lb < 0 < ub.
// ERROR: Value mismatch
module {
  tt.func public @src(%lb: i32, %ub: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %lb to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }

  tt.func public @tgt(%lb: i32, %ub: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for unsigned %i = %lb to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }
}
