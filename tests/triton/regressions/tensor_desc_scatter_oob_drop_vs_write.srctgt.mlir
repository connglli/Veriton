// Upstream Triton regression: python/test/unit/language/test_tensor_descriptor.py (descriptor_scatter)
// Lowering descriptor_scatter to unmasked direct stores triggers UB when row indices are OOB.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%base: !tt.ptr<i32>, %rows: tensor<8xi32>, %vals: tensor<8x8xi32>) {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c8_64 = arith.constant 8 : i64
    %c1_64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c2], [%c8_64, %c1_64] : <i32>, <1x8xi32>
    tt.descriptor_scatter %desc[%rows, %c0], %vals : !tt.tensordesc<1x8xi32>, tensor<8xi32>, i32, tensor<8x8xi32>
    tt.return
  }

  tt.func public @tgt(%base: !tt.ptr<i32>, %rows: tensor<8xi32>, %vals: tensor<8x8xi32>) {
    %c8 = arith.constant dense<8> : tensor<8x8xi32>
    %cols = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %re = tt.expand_dims %rows {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %rb = tt.broadcast %re : tensor<8x1xi32> -> tensor<8x8xi32>
    %ce = tt.expand_dims %cols {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<8x8xi32>
    %rm = arith.muli %rb, %c8 : tensor<8x8xi32>
    %off = arith.addi %rm, %cb : tensor<8x8xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<8x8x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %off : tensor<8x8x!tt.ptr<i32>>, tensor<8x8xi32>
    tt.store %ptrs, %vals : tensor<8x8x!tt.ptr<i32>>
    tt.return
  }
}
