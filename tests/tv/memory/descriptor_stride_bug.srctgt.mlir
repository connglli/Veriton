// RUN: not %veriton-tv %s | grep -q "Transformation doesn't verify!"
module {
  tt.func @src(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32}) -> tensor<2x2xi32> {
    %c4 = arith.constant 4 : i32
    %c0 = arith.constant 0 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, <2x2xi32>
    %r = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<2x2xi32> -> tensor<2x2xi32>
    tt.return %r : tensor<2x2xi32>
  }

  tt.func @tgt(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32}) -> tensor<2x2xi32> {
    %c4 = arith.constant 4 : i32
    %c0 = arith.constant 0 : i32
    %c2_64 = arith.constant 2 : i64
    %c1_64 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%c4, %c4], [%c2_64, %c1_64] : <i32>, <2x2xi32>
    %r = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<2x2xi32> -> tensor<2x2xi32>
    tt.return %r : tensor<2x2xi32>
  }
}
