// Upstream Triton executable test: python/test/unit/language/test_core.py (test_for_iv)
// Verifies 64-bit loop induction variable arithmetic above 2^35 across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0=34359738368 --arg=1=34359738378
// CHECK: Status: UB-free
// CHECK: ret_0 = #x0000002800000014
module {
  tt.func public @for_i64_iv(%lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %r = scf.for %i = %lo to %hi step %c2 iter_args(%acc = %c0) -> (i64) : i64 {
      %n = arith.addi %acc, %i : i64
      scf.yield %n : i64
    }
    tt.return %r : i64
  }
}
