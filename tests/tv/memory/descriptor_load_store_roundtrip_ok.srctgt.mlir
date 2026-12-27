// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %v: tensor<4xi32>) -> tensor<4xi32> {
    %c4 = arith.constant 4 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%c4], [%c1] : <i32>, <4xi32>
    tt.descriptor_store %d[%c0], %v : !tt.tensordesc<4xi32>, tensor<4xi32>
    %r = tt.descriptor_load %d[%c0] : !tt.tensordesc<4xi32> -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func @tgt(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %v: tensor<4xi32>) -> tensor<4xi32> {
    %idx = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %idx : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %ptrs, %v : tensor<4x!tt.ptr<i32>>
    tt.return %v : tensor<4xi32>
  }
}
