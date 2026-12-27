// Verify MLIR scf.for no-overflow UB rule (SCFOps.td: LB + n*Step must be
// representable in the IV type): both --convert-scf-to-cf (wrapping) and
// --canonicalize (folds to 1) soundly refine the UB source, and veriton-exec /
// veriton-eval both report UB on the overflowing IV increment.
// RUN: %veriton-tv --unroll=8 --passes="convert-scf-to-cf" %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --unroll=8 --passes="canonicalize" %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --unroll=8 --concrete-precheck --passes="canonicalize" %s | grep -q "Transformation seems to be correct!"
// RUN: bash -c '%veriton-exec %s | grep -q "Status: Always UB"'
// RUN: bash -c '%veriton-eval --eval %s | grep -q "Outcome: UB (scf.for IV increment overflow)"'
module {
  tt.func @wrap_loop() -> i32 {
    %lb = arith.constant 100 : i8
    %ub = arith.constant 101 : i8
    %st = arith.constant 90 : i8
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cnt = scf.for %i = %lb to %ub step %st iter_args(%a = %c0) -> (i32) : i8 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %cnt : i32
  }
}
