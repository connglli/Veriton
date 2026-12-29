// Upstream Triton executable tests: python/test/unit/language/test_core.py
// (test_histogram_silent_data_corruption & test_histogram_compare_mask).
// 1-bin histogram must not touch z[1]; compare-masked histogram store only writes nonzero bins.
// RUN: %veriton-eval --eval --dump-mem --func=hist_1bin --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=00000000 --mem=0x20000=0500000009000000 %s | grep -q "mem\[0x20000\] = 0x01"
// RUN: %veriton-eval --eval --dump-mem --func=hist_1bin --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=00000000 --mem=0x20000=0500000009000000 %s | grep -vq "mem\[0x20004\]"
// RUN: %veriton-eval --eval --dump-mem --func=hist_compare_mask --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=00000000020000000200000000000000 --mem=0x20000=00000000000000000000000000000000 %s | grep -q "mem\[0x20000\] = 0x02"
// RUN: %veriton-eval --eval --dump-mem --func=hist_compare_mask --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=00000000020000000200000000000000 --mem=0x20000=00000000000000000000000000000000 %s | grep -vq "mem\[0x20004\]"
// RUN: %veriton-exec --func=hist_compare_mask %s | grep -q "Sample defined execution"
module {
  tt.func public @hist_1bin(%x_ptr: !tt.ptr<i32>, %z_ptr: !tt.ptr<i32>) {
    %c0 = arith.constant dense<0> : tensor<1xi32>
    %xb = tt.splat %x_ptr : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %c0 : tensor<1x!tt.ptr<i32>>, tensor<1xi32>
    %x = tt.load %xp : tensor<1x!tt.ptr<i32>>
    %h = tt.histogram %x : tensor<1xi32> -> tensor<1xi32>
    %zb = tt.splat %z_ptr : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %zp = tt.addptr %zb, %c0 : tensor<1x!tt.ptr<i32>>, tensor<1xi32>
    tt.store %zp, %h : tensor<1x!tt.ptr<i32>>
    tt.return
  }

  tt.func public @hist_compare_mask(%x_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) {
    %c0 = arith.constant dense<0> : tensor<4xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %x_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<i32>>
    %h = tt.histogram %x : tensor<4xi32> -> tensor<4xi32>
    %mask = arith.cmpi sgt, %h, %c0 : tensor<4xi32>
    %ob = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %h, %mask : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
