// Upstream Triton regression: test/Triton/combine.mlir (@test_not_combine_addptr_pattern)
// Combining mixed-width i16 and i32 addptr offsets by narrowing i32 to i16 miscompiles.
// ERROR: Value mismatch
module {
  tt.func public @src(%base: !tt.ptr<f32>, %o16: tensor<4xi16>, %o32: tensor<4xi32>) -> tensor<4x!tt.ptr<f32>> {
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p1 = tt.addptr %bp, %o16 : tensor<4x!tt.ptr<f32>>, tensor<4xi16>
    %p2 = tt.addptr %p1, %o32 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.return %p2 : tensor<4x!tt.ptr<f32>>
  }

  tt.func public @tgt(%base: !tt.ptr<f32>, %o16: tensor<4xi16>, %o32: tensor<4xi32>) -> tensor<4x!tt.ptr<f32>> {
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %tr = arith.trunci %o32 : tensor<4xi32> to tensor<4xi16>
    %sum = arith.addi %o16, %tr : tensor<4xi16>
    %p2 = tt.addptr %bp, %sum : tensor<4x!tt.ptr<f32>>, tensor<4xi16>
    tt.return %p2 : tensor<4x!tt.ptr<f32>>
  }
}
