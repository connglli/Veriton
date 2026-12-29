// Upstream Triton executable regression: python/test/unit/language/test_core.py
// (test_constexpr_if_return, issue #4883, plus atomic_rmw / atomic_cas).
// Checks atomic_add + conditional early-return store across veriton-eval (--mem)
// and veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=03000000 --mem=0x20000=ffffffff %s | grep -q "mem\[0x10000\] = 0x04"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=03000000 --mem=0x20000=ffffffff %s | grep -q "mem\[0x20000\] = 0x03"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=01000000 --mem=0x20000=ffffffff %s | grep -vq "mem\[0x20000\]"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @if_return_atomic(%sem: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %prev = tt.atomic_rmw add, acq_rel, gpu, %sem, %c1 : (!tt.ptr<i32>, i32) -> i32
    %next = arith.addi %prev, %c1 : i32
    %done = arith.cmpi eq, %next, %c4 : i32
    scf.if %done {
      %pid = tt.get_program_id x : i32
      %val = arith.addi %pid, %prev : i32
      tt.store %out, %val : !tt.ptr<i32>
    }
    tt.return
  }
}
