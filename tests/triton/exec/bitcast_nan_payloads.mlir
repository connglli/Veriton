// Upstream Triton executable test: python/test/unit/language/test_core.py (test_bitcast)
// Custom quiet-NaN payload 0x7fc12345 is preserved bit-for-bit across load -> bitcast -> negf -> absf -> store.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=4523c17f %s | grep -q "mem\[0x20000\] = 0x45"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=4523c17f %s | grep -q "mem\[0x20001\] = 0x23"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=4523c17f %s | grep -q "mem\[0x20002\] = 0xc1"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=4523c17f %s | grep -q "mem\[0x20003\] = 0x7f"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @nan_payload_preserve(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %x = tt.load %in : !tt.ptr<f32>
    %xi = tt.bitcast %x : f32 -> i32
    %xf = tt.bitcast %xi : i32 -> f32
    %n = arith.negf %xf : f32
    %a = math.absf %n : f32
    tt.store %out, %a : !tt.ptr<f32>
    tt.return
  }
}
