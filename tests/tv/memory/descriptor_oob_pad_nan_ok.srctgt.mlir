// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4xf32> {
    %c2 = arith.constant 2 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%c2], [%c1] {padding = 2 : i32} : <f32>, <4xf32>
    %r = tt.descriptor_load %d[%c0] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func @tgt(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4xf32> {
    %idx = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c2 = arith.constant dense<2> : tensor<4xi32>
    %mask = arith.cmpi slt, %idx, %c2 : tensor<4xi32>
    %nan = arith.constant dense<0x7FC00000> : tensor<4xf32>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptrs = tt.addptr %bp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %r = tt.load %ptrs, %mask, %nan : tensor<4x!tt.ptr<f32>>
    tt.return %r : tensor<4xf32>
  }
}
