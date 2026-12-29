// Upstream Triton regression: python/test/unit/language/test_core.py (test_histogram_silent_data_corruption)
// Storing a 1-element histogram into a 2-element buffer must not overwrite element 1.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%x_ptr: !tt.ptr<i32>, %z_ptr: !tt.ptr<i32>) {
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

  tt.func public @tgt(%x_ptr: !tt.ptr<i32>, %z_ptr: !tt.ptr<i32>) {
    %c0 = arith.constant dense<0> : tensor<1xi32>
    %r2 = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %xb = tt.splat %x_ptr : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %c0 : tensor<1x!tt.ptr<i32>>, tensor<1xi32>
    %x = tt.load %xp : tensor<1x!tt.ptr<i32>>
    %h = tt.histogram %x : tensor<1xi32> -> tensor<1xi32>
    %h2 = tt.broadcast %h : tensor<1xi32> -> tensor<2xi32>
    %zb = tt.splat %z_ptr : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %zp = tt.addptr %zb, %r2 : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    tt.store %zp, %h2 : tensor<2x!tt.ptr<i32>>
    tt.return
  }
}
