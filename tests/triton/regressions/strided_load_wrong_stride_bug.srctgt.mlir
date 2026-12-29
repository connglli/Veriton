// Upstream Triton regression: python/test/unit/language/test_core.py (test_strided_load)
// Swapping row and column strides in a 2D strided load reads wrong addresses (OOB UB).
// ERROR: Source is more defined than target
module {
  tt.func public @src(%base: !tt.ptr<i32>) -> tensor<2x4xi32> {
    %r0 = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %r1 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c8 = arith.constant dense<8> : tensor<2x4xi32>
    %c2 = arith.constant dense<2> : tensor<2x4xi32>
    %e0 = tt.expand_dims %r0 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %b0 = tt.broadcast %e0 : tensor<2x1xi32> -> tensor<2x4xi32>
    %e1 = tt.expand_dims %r1 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %b1 = tt.broadcast %e1 : tensor<1x4xi32> -> tensor<2x4xi32>
    %m0 = arith.muli %b0, %c8 : tensor<2x4xi32>
    %m1 = arith.muli %b1, %c2 : tensor<2x4xi32>
    %off = arith.addi %m0, %m1 : tensor<2x4xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %off : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    %v = tt.load %ptrs : tensor<2x4x!tt.ptr<i32>>
    tt.return %v : tensor<2x4xi32>
  }

  tt.func public @tgt(%base: !tt.ptr<i32>) -> tensor<2x4xi32> {
    %r0 = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %r1 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c8 = arith.constant dense<8> : tensor<2x4xi32>
    %c2 = arith.constant dense<2> : tensor<2x4xi32>
    %e0 = tt.expand_dims %r0 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %b0 = tt.broadcast %e0 : tensor<2x1xi32> -> tensor<2x4xi32>
    %e1 = tt.expand_dims %r1 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %b1 = tt.broadcast %e1 : tensor<1x4xi32> -> tensor<2x4xi32>
    %m0 = arith.muli %b0, %c2 : tensor<2x4xi32>
    %m1 = arith.muli %b1, %c8 : tensor<2x4xi32>
    %off = arith.addi %m0, %m1 : tensor<2x4xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %off : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    %v = tt.load %ptrs : tensor<2x4x!tt.ptr<i32>>
    tt.return %v : tensor<2x4xi32>
  }
}
