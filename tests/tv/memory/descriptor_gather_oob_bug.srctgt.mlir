// RUN: not %veriton-tv %s | grep -q "Transformation doesn't verify!"
module {
  tt.func @src(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %rows: tensor<8xi32>) -> tensor<8x8xi32> {
    %c16 = arith.constant 16 : i32
    %c0 = arith.constant 0 : i32
    %c8_64 = arith.constant 8 : i64
    %c1_64 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%c16, %c16], [%c8_64, %c1_64] : <i32>, <1x8xi32>
    %r = tt.descriptor_gather %d[%rows, %c0] : (!tt.tensordesc<1x8xi32>, tensor<8xi32>, i32) -> tensor<8x8xi32>
    tt.return %r : tensor<8x8xi32>
  }

  tt.func @tgt(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %rows: tensor<8xi32>) -> tensor<8x8xi32> {
    %c8 = arith.constant dense<8> : tensor<8xi32>
    %r8 = arith.muli %rows, %c8 : tensor<8xi32>
    %r8e = tt.expand_dims %r8 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %r8b = tt.broadcast %r8e : tensor<8x1xi32> -> tensor<8x8xi32>
    %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<8x8xi32>
    %offs = arith.addi %r8b, %cb : tensor<8x8xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<8x8x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %offs : tensor<8x8x!tt.ptr<i32>>, tensor<8x8xi32>
    // Bug: unconditionally loads even when %rows is negative or >= 16.
    %r = tt.load %ptrs : tensor<8x8x!tt.ptr<i32>>
    tt.return %r : tensor<8x8xi32>
  }
}
