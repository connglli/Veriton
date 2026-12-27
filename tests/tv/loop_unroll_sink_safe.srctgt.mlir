// Sound bounded unrolling (#sink-safe): equivalent loops with symbolic bound verify cleanly
// even when max trip count exceeds --unroll=3.
// TEST-ARGS: --unroll=3
module {
  tt.func public @src(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %next = arith.addi %acc, %c1 : i32
      scf.yield %next : i32
    }
    tt.return %r : i32
  }
  tt.func public @tgt(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %next = arith.addi %c1, %acc : i32
      scf.yield %next : i32
    }
    tt.return %r : i32
  }
}
