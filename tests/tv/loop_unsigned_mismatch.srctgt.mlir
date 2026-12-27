// Dropping `unsigned` on scf.for miscompiles when ub has high bit set.
// TEST-ARGS: --unroll=4
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src() -> i32 {
    %lb = arith.constant 2147483647 : i32
    %ub = arith.constant -2147483647 : i32
    %st = arith.constant 1 : i32
    %c0 = arith.constant 0 : i32
    %r = scf.for unsigned %iv = %lb to %ub step %st iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %st : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }
  tt.func public @tgt() -> i32 {
    %lb = arith.constant 2147483647 : i32
    %ub = arith.constant -2147483647 : i32
    %st = arith.constant 1 : i32
    %c0 = arith.constant 0 : i32
    %r = scf.for %iv = %lb to %ub step %st iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %st : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }
}
