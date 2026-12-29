// Upstream Triton regression: test/Triton/rewrite-tensor-descriptor-to-pointer.mlir (@dynamic_shape)
// Dynamic tensor descriptor shape is unsigned (extui); sign-extending with extsi
// makes shapes >= 2^31 negative and masks all lanes out to zero.
// ERROR: Value mismatch
module {
  tt.func public @src(%base: !tt.ptr<f32>, %shape: i32) -> tensor<4xf32> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %base, [%shape], [%c1_i64] : <f32>, <4xf32>
    %val = tt.descriptor_load %desc[%c0_i32] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %val : tensor<4xf32>
  }

  tt.func public @tgt(%base: !tt.ptr<f32>, %shape: i32) -> tensor<4xf32> {
    %z = arith.constant dense<0.0> : tensor<4xf32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %r64 = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %sh64 = arith.extsi %shape : i32 to i64
    %ssh = tt.splat %sh64 : i64 -> tensor<4xi64>
    %mask = arith.cmpi slt, %r64, %ssh : tensor<4xi64>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptrs = tt.addptr %bp, %r64 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
    %val = tt.load %ptrs, %mask, %z : tensor<4x!tt.ptr<f32>>
    tt.return %val : tensor<4xf32>
  }
}
