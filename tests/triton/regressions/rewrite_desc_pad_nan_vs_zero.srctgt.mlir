// Upstream Triton regression: test/Triton/rewrite-tensor-descriptor-to-pointer.mlir
// Lowering a PAD_NAN tensor descriptor load with other=0.0 instead of NaN miscompiles OOB lanes.
// ERROR: Value mismatch
module {
  tt.func public @src(%base: !tt.ptr<f32>, %coord: i32) -> tensor<4xf32> {
    %c2_i32 = arith.constant 2 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2_i32], [%c1_i64] {padding = 2 : i32} : <f32>, <4xf32>
    %val = tt.descriptor_load %desc[%coord] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %val : tensor<4xf32>
  }

  tt.func public @tgt(%base: !tt.ptr<f32>, %coord: i32) -> tensor<4xf32> {
    %c0 = arith.constant dense<0> : tensor<4xi64>
    %c2 = arith.constant dense<2> : tensor<4xi64>
    %z = arith.constant dense<0.0> : tensor<4xf32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %r64 = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %c64 = arith.extsi %coord : i32 to i64
    %sc = tt.splat %c64 : i64 -> tensor<4xi64>
    %idx = arith.addi %sc, %r64 : tensor<4xi64>
    %ge = arith.cmpi sge, %idx, %c0 : tensor<4xi64>
    %lt = arith.cmpi slt, %idx, %c2 : tensor<4xi64>
    %mask = arith.andi %ge, %lt : tensor<4xi1>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptrs = tt.addptr %bp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
    %val = tt.load %ptrs, %mask, %z : tensor<4x!tt.ptr<f32>>
    tt.return %val : tensor<4xf32>
  }
}
