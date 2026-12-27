// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %v: tensor<8x8xi32>) -> tensor<8x8xi32> {
    %c16 = arith.constant 16 : i32
    %c0 = arith.constant 0 : i32
    %c8_64 = arith.constant 8 : i64
    %c1_64 = arith.constant 1 : i64
    %rows = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %d = tt.make_tensor_descriptor %base, [%c16, %c16], [%c8_64, %c1_64] : <i32>, <1x8xi32>
    tt.descriptor_scatter %d[%rows, %c0], %v : !tt.tensordesc<1x8xi32>, tensor<8xi32>, i32, tensor<8x8xi32>
    %r = tt.descriptor_gather %d[%rows, %c0] : (!tt.tensordesc<1x8xi32>, tensor<8xi32>, i32) -> tensor<8x8xi32>
    tt.return %r : tensor<8x8xi32>
  }

  tt.func @tgt(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %v: tensor<8x8xi32>) -> tensor<8x8xi32> {
    %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %offs = tt.reshape %r : tensor<64xi32> -> tensor<8x8xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<8x8x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %offs : tensor<8x8x!tt.ptr<i32>>, tensor<8x8xi32>
    tt.store %ptrs, %v : tensor<8x8x!tt.ptr<i32>>
    tt.return %v : tensor<8x8xi32>
  }
}
