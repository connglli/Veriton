// Buggy target: clamps out-of-range inputs into [0, 3] before histogramming.
module {
  tt.func public @k_histogram_oor(%x_ptr: !tt.ptr<i32>, %z_ptr: !tt.ptr<i32>) {
    %c0 = arith.constant dense<0> : tensor<8xi32>
    %c3 = arith.constant dense<3> : tensor<8xi32>
    %off8 = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %off4 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %x_ptr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %off8 : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %x = tt.load %xp : tensor<8x!tt.ptr<i32>>
    %lo = arith.maxsi %x, %c0 : tensor<8xi32>
    %cl = arith.minsi %lo, %c3 : tensor<8xi32>
    %h = tt.histogram %cl : tensor<8xi32> -> tensor<4xi32>
    %zb = tt.splat %z_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %zp = tt.addptr %zb, %off4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %zp, %h : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
