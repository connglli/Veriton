// Upstream Triton executable test: python/test/unit/language/test_core.py (test_atomic_load_store, test_atomic_cas)
// Verifies masked atomic_load, atomic_store, and atomic_cas hit vs miss via veriton-eval & veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=05000000 --mem=0x20000=09000000 %s | grep -q "ret_0 = 0x5"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=05000000 --mem=0x20000=09000000 %s | grep -q "ret_1 = 0x9"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=05000000 --mem=0x20000=09000000 %s | grep -q "ret_2 = 0x2a"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=05000000 --mem=0x20000=09000000 %s | grep -q "mem\[0x10000\] = 0x2a"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=05000000 --mem=0x20000=09000000 %s | grep -q "mem\[0x20000\] = 0x63"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @atomic_ops(%p0: !tt.ptr<i32>, %p1: !tt.ptr<i32>) -> (i32, i32, i32) {
    %c5 = arith.constant 5 : i32
    %c7 = arith.constant 7 : i32
    %c42 = arith.constant 42 : i32
    %c99 = arith.constant 99 : i32
    %true = arith.constant true
    %old0 = tt.atomic_cas acq_rel, gpu, %p0, %c5, %c42 : (!tt.ptr<i32>, i32, i32) -> i32
    %old1 = tt.atomic_cas acq_rel, gpu, %p1, %c7, %c42 : (!tt.ptr<i32>, i32, i32) -> i32
    tt.atomic_store release, gpu, %p1, %c99 : !tt.ptr<i32>
    %ld = tt.atomic_load acquire, gpu, %p0, %true : (!tt.ptr<i32>, i1) -> i32
    tt.return %old0, %old1, %ld : i32, i32, i32
  }
}
