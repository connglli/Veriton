// Upstream Triton executable test: python/test/unit/language/test_core.py (test_load_store_same_ptr)
// Verifies store-to-load forwarding on the same pointer via veriton-eval & veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=42 --mem=0x10000=01000000 %s | grep -q "ret_0 = 0x2b"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=42 --mem=0x10000=01000000 %s | grep -q "mem\[0x10000\] = 0x2b"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @same_ptr(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %old = tt.load %p : !tt.ptr<i32>
    %s = arith.addi %old, %v : i32
    tt.store %p, %s : !tt.ptr<i32>
    %r = tt.load %p : !tt.ptr<i32>
    tt.return %r : i32
  }
}
