// Upstream Triton executable test: python/test/unit/language/test_core.py (test_for_iv)
// Live GPU vs veriton-eval bit-exact cross-check on 64-bit induction variable above 2^35.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i64:[34359738368] --arg=1=buf:i64:[34359738380] --arg=2=buf:i64:1 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_for_i64(%LO: !tt.ptr<i64>, %HI: !tt.ptr<i64>, %O: !tt.ptr<i64>) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %lo = tt.load %LO : !tt.ptr<i64>
    %hi = tt.load %HI : !tt.ptr<i64>
    %r = scf.for %i = %lo to %hi step %c2 iter_args(%acc = %c0) -> (i64) : i64 {
      %n = arith.addi %acc, %i : i64
      scf.yield %n : i64
    }
    tt.store %O, %r : !tt.ptr<i64>
    tt.return
  }
}
