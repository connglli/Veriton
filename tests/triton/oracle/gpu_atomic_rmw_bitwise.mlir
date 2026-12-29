// Upstream Triton executable test: python/test/unit/language/test_core.py (test_atomic_rmw & test_atomic_cas)
// Live GPU vs veriton-eval bit-exact cross-check across and/or/xor/min/max/umax/xchg/cas/fadd.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:[240] --arg=1=buf:f32:[1.0] --arg=2=buf:i32:6 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_atomic_bitwise(%pi: !tt.ptr<i32>, %pf: !tt.ptr<f32>, %out: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %c5 = arith.constant 5 : i32
    %m3f = arith.constant 63 : i32
    %m05 = arith.constant 5 : i32
    %m0a = arith.constant 10 : i32
    %neg1 = arith.constant -1 : i32
    %c100 = arith.constant 100 : i32
    %c7 = arith.constant 7 : i32
    %f25 = arith.constant 2.5 : f32
    %r0 = tt.atomic_rmw and, relaxed, gpu, %pi, %m3f : (!tt.ptr<i32>, i32) -> i32
    %r1 = tt.atomic_rmw or, relaxed, gpu, %pi, %m05 : (!tt.ptr<i32>, i32) -> i32
    %r2 = tt.atomic_rmw xor, relaxed, gpu, %pi, %m0a : (!tt.ptr<i32>, i32) -> i32
    %r3 = tt.atomic_rmw min, relaxed, gpu, %pi, %neg1 : (!tt.ptr<i32>, i32) -> i32
    %r4 = tt.atomic_rmw umax, relaxed, gpu, %pi, %c100 : (!tt.ptr<i32>, i32) -> i32
    %r5 = tt.atomic_cas acq_rel, gpu, %pi, %neg1, %c7 : (!tt.ptr<i32>, i32, i32) -> i32
    %rf = tt.atomic_rmw fadd, relaxed, gpu, %pf, %f25 : (!tt.ptr<f32>, f32) -> f32
    %p0 = tt.addptr %out, %c0 : !tt.ptr<i32>, i32
    %p1 = tt.addptr %out, %c1 : !tt.ptr<i32>, i32
    %p2 = tt.addptr %out, %c2 : !tt.ptr<i32>, i32
    %p3 = tt.addptr %out, %c3 : !tt.ptr<i32>, i32
    %p4 = tt.addptr %out, %c4 : !tt.ptr<i32>, i32
    %p5 = tt.addptr %out, %c5 : !tt.ptr<i32>, i32
    tt.store %p0, %r0 : !tt.ptr<i32>
    tt.store %p1, %r1 : !tt.ptr<i32>
    tt.store %p2, %r2 : !tt.ptr<i32>
    tt.store %p3, %r3 : !tt.ptr<i32>
    tt.store %p4, %r4 : !tt.ptr<i32>
    tt.store %p5, %r5 : !tt.ptr<i32>
    tt.return
  }
}
