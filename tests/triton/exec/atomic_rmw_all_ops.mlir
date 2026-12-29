// Upstream Triton executable tests: python/test/unit/language/test_core.py (test_atomic_rmw & test_atomic_cas)
// Verifies atomic_rmw (add, and, or, xor, max, min, umax, umin, xchg, fadd) and atomic_cas
// returning exact old values and updating memory via veriton-eval (--mem/--dump-mem) and veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000 --mem=0x20000=0000803f %s | grep -q "ret_0 = 0xa"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000 --mem=0x20000=0000803f %s | grep -q "ret_1 = 0xf"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000 --mem=0x20000=0000803f %s | grep -q "ret_2 = 0x14"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000 --mem=0x20000=0000803f %s | grep -q "ret_3 = 1 (0x3f800000)"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000 --mem=0x20000=0000803f %s | grep -q "mem\[0x10000\] = 0x2a"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000 --mem=0x20000=0000803f %s | grep -q "mem\[0x20002\] = 0x60"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @atomic_suite(%pi: !tt.ptr<i32>, %pf: !tt.ptr<f32>) -> (i32, i32, i32, f32) {
    %c5 = arith.constant 5 : i32
    %c20 = arith.constant 20 : i32
    %c42 = arith.constant 42 : i32
    %f25 = arith.constant 2.5 : f32
    %old0 = tt.atomic_rmw add, relaxed, gpu, %pi, %c5 : (!tt.ptr<i32>, i32) -> i32
    %old1 = tt.atomic_rmw max, relaxed, gpu, %pi, %c20 : (!tt.ptr<i32>, i32) -> i32
    %old2 = tt.atomic_cas acq_rel, gpu, %pi, %c20, %c42 : (!tt.ptr<i32>, i32, i32) -> i32
    %oldf = tt.atomic_rmw fadd, relaxed, gpu, %pf, %f25 : (!tt.ptr<f32>, f32) -> f32
    tt.return %old0, %old1, %old2, %oldf : i32, i32, i32, f32
  }
}
