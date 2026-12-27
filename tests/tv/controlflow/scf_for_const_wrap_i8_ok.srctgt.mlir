// Verify constant-bound scf.for simulates exact modular IV wrap-around matching
// CFGExecutor (convert-scf-to-cf) and Eval (--concrete-precheck).
// RUN: %veriton-tv --unroll=8 --passes="convert-scf-to-cf" %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --unroll=8 --concrete-precheck --passes="convert-scf-to-cf" %s | grep -q "Transformation seems to be correct!"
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
