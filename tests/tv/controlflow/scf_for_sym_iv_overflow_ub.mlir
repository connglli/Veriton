// Verify symbolic scf.for IV increment overflow triggers UB (while non-overflow
// inputs remain defined) consistently in veriton-tv, veriton-exec, and veriton-eval.
// RUN: %veriton-tv --unroll=8 --passes="canonicalize" %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --unroll=8 --concrete-precheck --passes="canonicalize" %s | grep -q "Transformation seems to be correct!"
// RUN: bash -c '%veriton-exec --check-ub %s; test $? -eq 1'
// RUN: bash -c '%veriton-eval --eval --arg=0=100 %s | grep -q "Outcome: UB (scf.for IV increment overflow)"'
// RUN: bash -c '%veriton-eval --eval --arg=0=10 %s | grep -q "Outcome: OK"'
module {
  tt.func @sym_iv_overflow(%lb: i8) -> i32 {
    %c1 = arith.constant 1 : i8
    %ub = arith.addi %lb, %c1 : i8
    %st = arith.constant 90 : i8
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %cnt = scf.for %i = %lb to %ub step %st iter_args(%a = %z) -> (i32) : i8 {
      %n = arith.addi %a, %one : i32
      scf.yield %n : i32
    }
    tt.return %cnt : i32
  }
}
