// Upstream Triton regression: test/Triton/combine.mlir (@test_not_combine_addptr_pattern_overflow)
// Combining nested addptr(addptr(p, 127:i8), 1:i8) into addptr(p, -128:i8) wraps signed i8 offsets.
// ERROR: Value mismatch
module {
  tt.func public @src(%base: !tt.ptr<f32>) -> tensor<4x!tt.ptr<f32>> {
    %c127 = arith.constant dense<127> : tensor<4xi8>
    %c1 = arith.constant dense<1> : tensor<4xi8>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p1 = tt.addptr %bp, %c127 : tensor<4x!tt.ptr<f32>>, tensor<4xi8>
    %p2 = tt.addptr %p1, %c1 : tensor<4x!tt.ptr<f32>>, tensor<4xi8>
    tt.return %p2 : tensor<4x!tt.ptr<f32>>
  }

  tt.func public @tgt(%base: !tt.ptr<f32>) -> tensor<4x!tt.ptr<f32>> {
    %cm128 = arith.constant dense<-128> : tensor<4xi8>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p2 = tt.addptr %bp, %cm128 : tensor<4x!tt.ptr<f32>>, tensor<4xi8>
    tt.return %p2 : tensor<4x!tt.ptr<f32>>
  }
}
