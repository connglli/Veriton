// Upstream Triton executable test: python/test/unit/language/test_core.py (test_atomic_cas, test_atomic_rmw fadd)
// Live GPU vs veriton-eval bit-exact cross-check on atomic_cas hit/miss and atomic_rmw fadd.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:[5] --arg=1=buf:i32:[9] --arg=2=buf:f32:[1.5] --arg=3=buf:i32:2 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_cas_fadd(%P0: !tt.ptr<i32>, %P1: !tt.ptr<i32>, %PF: !tt.ptr<f32>, %O: !tt.ptr<i32>) {
    %c5 = arith.constant 5 : i32
    %c7 = arith.constant 7 : i32
    %c42 = arith.constant 42 : i32
    %c1 = arith.constant 1 : i32
    %f25 = arith.constant 2.5 : f32
    %r0 = tt.atomic_cas acq_rel, gpu, %P0, %c5, %c42 : (!tt.ptr<i32>, i32, i32) -> i32
    %r1 = tt.atomic_cas acq_rel, gpu, %P1, %c7, %c42 : (!tt.ptr<i32>, i32, i32) -> i32
    %rf = tt.atomic_rmw fadd, relaxed, gpu, %PF, %f25 : (!tt.ptr<f32>, f32) -> f32
    tt.store %O, %r0 : !tt.ptr<i32>
    %o1 = tt.addptr %O, %c1 : !tt.ptr<i32>, i32
    tt.store %o1, %r1 : !tt.ptr<i32>
    tt.return
  }
}
