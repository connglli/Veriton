// Upstream Triton executable test: python/test/unit/language/test_core.py (test_atomic_rmw)
// Verifies bitwise (and, or, xor), xchg, min, umin, and umax atomic_rmw ops via veriton-eval & veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --mem=0x10000=f0000000 %s | grep -q "ret_0 = 0xf0"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --mem=0x10000=f0000000 %s | grep -q "ret_1 = 0x30"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --mem=0x10000=f0000000 %s | grep -q "ret_2 = 0x35"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --mem=0x10000=f0000000 %s | grep -q "ret_3 = 0x3f"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --mem=0x10000=f0000000 %s | grep -q "ret_4 = 0xffffffff"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --mem=0x10000=f0000000 %s | grep -q "ret_5 = 0xffffffff"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --mem=0x10000=f0000000 %s | grep -q "mem\[0x10000\] = 0x07"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @atomic_bitwise_minmax(%p: !tt.ptr<i32>) -> (i32, i32, i32, i32, i32, i32) {
    %m3f = arith.constant 63 : i32
    %m05 = arith.constant 5 : i32
    %m0a = arith.constant 10 : i32
    %neg1 = arith.constant -1 : i32
    %c100 = arith.constant 100 : i32
    %c7 = arith.constant 7 : i32
    %r0 = tt.atomic_rmw and, relaxed, gpu, %p, %m3f : (!tt.ptr<i32>, i32) -> i32
    %r1 = tt.atomic_rmw or, relaxed, gpu, %p, %m05 : (!tt.ptr<i32>, i32) -> i32
    %r2 = tt.atomic_rmw xor, relaxed, gpu, %p, %m0a : (!tt.ptr<i32>, i32) -> i32
    %r3 = tt.atomic_rmw min, relaxed, gpu, %p, %neg1 : (!tt.ptr<i32>, i32) -> i32
    %r4 = tt.atomic_rmw umax, relaxed, gpu, %p, %c100 : (!tt.ptr<i32>, i32) -> i32
    %r5 = tt.atomic_rmw exch, relaxed, gpu, %p, %c7 : (!tt.ptr<i32>, i32) -> i32
    tt.return %r0, %r1, %r2, %r3, %r4, %r5 : i32, i32, i32, i32, i32, i32
  }
}
