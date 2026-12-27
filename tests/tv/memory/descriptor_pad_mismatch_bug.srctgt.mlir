// RUN: not %veriton-tv %s | grep -q "Value mismatch"
module {
  tt.func @src(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4xf32> {
    %c2 = arith.constant 2 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%c2], [%c1] {padding = 1 : i32} : <f32>, <4xf32>
    %r = tt.descriptor_load %d[%c0] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func @tgt(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4xf32> {
    %c2 = arith.constant 2 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%c2], [%c1] {padding = 2 : i32} : <f32>, <4xf32>
    %r = tt.descriptor_load %d[%c0] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
}
