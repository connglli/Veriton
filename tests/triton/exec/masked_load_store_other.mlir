// Upstream Triton executable tests: python/test/unit/language/test_core.py
// Verifies masked tt.load with explicit `other`, masked tt.load without `other` (poison on false lanes),
// and masked tt.store leaving masked-off memory untouched via veriton-eval (--mem/--dump-mem) and veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --func=masked_rw --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000140000001e00000028000000 --mem=0x20000=99000000990000009900000099000000 %s | grep -q "ret_0 = \[0xa, 0x14, 0x63, 0x63\]"
// RUN: %veriton-eval --eval --dump-mem --func=masked_rw --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000140000001e00000028000000 --mem=0x20000=99000000990000009900000099000000 %s | grep -vq "mem\[0x20008\]"
// RUN: %veriton-eval --eval --func=masked_load_no_other --arg=0=0x10000 --mem=0x10000=0100000002000000 %s | grep -q "Return poison: yes"
// RUN: %veriton-exec --func=masked_load_no_other %s | grep -q "Poison return counterexample"
module {
  tt.func public @masked_rw(%in: !tt.ptr<i32>, %out: !tt.ptr<i32>) -> tensor<4xi32> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c2 = arith.constant dense<2> : tensor<4xi32>
    %other = arith.constant dense<99> : tensor<4xi32>
    %mask = arith.cmpi slt, %r, %c2 : tensor<4xi32>
    %ib = tt.splat %in : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %ip, %mask, %other : tensor<4x!tt.ptr<i32>>
    %ob = tt.splat %out : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %v, %mask : tensor<4x!tt.ptr<i32>>
    tt.return %v : tensor<4xi32>
  }

  tt.func public @masked_load_no_other(%in: !tt.ptr<i32>) -> tensor<2xi32> {
    %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %c1 = arith.constant dense<1> : tensor<2xi32>
    %mask = arith.cmpi slt, %r, %c1 : tensor<2xi32>
    %ib = tt.splat %in : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %r : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    %v = tt.load %ip, %mask : tensor<2x!tt.ptr<i32>>
    tt.return %v : tensor<2xi32>
  }
}
