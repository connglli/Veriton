// Verify scf.for requires strictly positive step (signed > 0; unsigned != 0)
// in both veriton-exec and veriton-eval.
// RUN: bash -c '%veriton-exec --func=signed_neg_step %s | grep -q "Status: Always UB"'
// RUN: bash -c '%veriton-eval --eval --func=signed_neg_step %s | grep -q "Outcome: UB (scf.for non-positive step)"'
// RUN: bash -c '%veriton-exec --func=unsigned_zero_step %s | grep -q "Status: Always UB"'
// RUN: bash -c '%veriton-eval --eval --func=unsigned_zero_step %s | grep -q "Outcome: UB (scf.for non-positive step)"'
// RUN: %veriton-exec --func=unsigned_highbit_step --check-ub %s | grep -q "Status: UB-free"
// RUN: %veriton-eval --eval --func=unsigned_highbit_step %s | grep -q "Outcome: OK"
module {
  tt.func public @signed_neg_step() -> i32 {
    %c0 = arith.constant 0 : i32
    %c5 = arith.constant 5 : i32
    %cm1 = arith.constant -1 : i32
    %r = scf.for %i = %c0 to %c5 step %cm1 iter_args(%acc = %c0) -> (i32) : i32 {
      scf.yield %acc : i32
    }
    tt.return %r : i32
  }
  tt.func public @unsigned_zero_step() -> i32 {
    %c0 = arith.constant 0 : i32
    %c5 = arith.constant 5 : i32
    %r = scf.for unsigned %i = %c0 to %c5 step %c0 iter_args(%acc = %c0) -> (i32) : i32 {
      scf.yield %acc : i32
    }
    tt.return %r : i32
  }
  tt.func public @unsigned_highbit_step() -> i32 {
    %c0 = arith.constant 0 : i32
    %c5 = arith.constant 5 : i32
    %c_hi = arith.constant -1 : i32
    %r = scf.for unsigned %i = %c0 to %c5 step %c_hi iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c5 : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }
}
