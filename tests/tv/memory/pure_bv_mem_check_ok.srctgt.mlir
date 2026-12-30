// Verify dead-store elimination across a pure scf.if uses the pure-BV Check 3
// store-replay path (scalar mem_probe_init_val, no init_mem Array).
// RUN: bash -c 'set -o pipefail; out=$(%veriton-tv --smt-dump %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "mem_probe_init_val" && ! echo "$out" | grep -q "init_mem"'
// RUN: bash -c 'set -o pipefail; %veriton-tv %s | grep -q "Transformation seems to be correct!"'
module {
  tt.func @src(%p: !tt.ptr<i32>, %x: i32, %y: i32, %cond: i1) -> i32 {
    tt.store %p, %x : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %k = scf.if %cond -> (i32) {
      scf.yield %c1 : i32
    } else {
      scf.yield %c2 : i32
    }
    tt.store %p, %y : !tt.ptr<i32>
    tt.return %k : i32
  }

  tt.func @tgt(%p: !tt.ptr<i32>, %x: i32, %y: i32, %cond: i1) -> i32 {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %k = scf.if %cond -> (i32) {
      scf.yield %c1 : i32
    } else {
      scf.yield %c2 : i32
    }
    tt.store %p, %y : !tt.ptr<i32>
    tt.return %k : i32
  }
}
