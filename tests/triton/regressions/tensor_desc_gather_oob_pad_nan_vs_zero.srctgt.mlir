// Upstream Triton regression: python/test/unit/language/test_tensor_descriptor.py (descriptor_gather)
// Changing padding = 2 (PAD_NAN) to padding = 1 (PAD_ZERO) on make_tensor_descriptor miscompiles OOB lanes.
// ERROR: Value mismatch
module {
  tt.func public @src(%base: !tt.ptr<f32>, %rows: tensor<8xi32>, %col: i32) -> tensor<8x8xf32> {
    %c2 = arith.constant 2 : i32
    %c2_64 = arith.constant 2 : i64
    %c1_64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c2], [%c2_64, %c1_64] {padding = 2 : i32} : <f32>, <1x8xf32>
    %v = tt.descriptor_gather %desc[%rows, %col] : (!tt.tensordesc<1x8xf32>, tensor<8xi32>, i32) -> tensor<8x8xf32>
    tt.return %v : tensor<8x8xf32>
  }

  tt.func public @tgt(%base: !tt.ptr<f32>, %rows: tensor<8xi32>, %col: i32) -> tensor<8x8xf32> {
    %c2 = arith.constant 2 : i32
    %c2_64 = arith.constant 2 : i64
    %c1_64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c2], [%c2_64, %c1_64] {padding = 1 : i32} : <f32>, <1x8xf32>
    %v = tt.descriptor_gather %desc[%rows, %col] : (!tt.tensordesc<1x8xf32>, tensor<8xi32>, i32) -> tensor<8x8xf32>
    tt.return %v : tensor<8x8xf32>
  }
}
