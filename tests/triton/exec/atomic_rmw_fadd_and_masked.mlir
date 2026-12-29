// Upstream Triton executable test: python/test/unit/language/test_core.py (test_atomic_rmw fadd & predicate)
// Verifies atomic_rmw fadd and masked-off atomic_rmw no-op via veriton-eval & veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0000c03f --mem=0x20000=07000000 %s | grep -qF "ret_0 = 1.5 (0x3fc00000)"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0000c03f --mem=0x20000=07000000 %s | grep -q "mem\[0x10003\] = 0x40"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0000c03f --mem=0x20000=07000000 %s | grep -q "ret_1 = 0x7"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @atomic_fadd_mask(%pf: !tt.ptr<f32>, %pi: !tt.ptr<i32>) -> (f32, i32) {
    %c25 = arith.constant 2.5 : f32
    %c100 = arith.constant 100 : i32
    %false = arith.constant false
    %oldf = tt.atomic_rmw fadd, relaxed, gpu, %pf, %c25 : (!tt.ptr<f32>, f32) -> f32
    %skip = tt.atomic_rmw add, relaxed, gpu, %pi, %c100, %false : (!tt.ptr<i32>, i32, i1) -> i32
    %cur = tt.load %pi : !tt.ptr<i32>
    tt.return %oldf, %cur : f32, i32
  }
}
