// Upstream Triton regression: test/Triton/combine.mlir (@test_combine_broadcast_mul_reduce_wrong_axis)
// Folding broadcast+mul+reduce(axis=0) into tt.dot contracts the wrong axis (axis 1 instead of 0).
// TEST-ARGS: --concrete-precheck
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %ae = tt.expand_dims %a {axis = 2 : i32} : tensor<4x4xf32> -> tensor<4x4x1xf32>
    %ab = tt.broadcast %ae : tensor<4x4x1xf32> -> tensor<4x4x4xf32>
    %be = tt.expand_dims %b {axis = 0 : i32} : tensor<4x4xf32> -> tensor<1x4x4xf32>
    %bb = tt.broadcast %be : tensor<1x4x4xf32> -> tensor<4x4x4xf32>
    %prod = arith.mulf %ab, %bb : tensor<4x4x4xf32>
    %res = "tt.reduce"(%prod) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %y : f32
      tt.reduce.return %s : f32
    }) : (tensor<4x4x4xf32>) -> tensor<4x4xf32>
    tt.return %res : tensor<4x4xf32>
  }

  tt.func public @tgt(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %zero = arith.constant dense<0.0> : tensor<4x4xf32>
    %res = tt.dot %a, %b, %zero, inputPrecision = ieee : tensor<4x4xf32> * tensor<4x4xf32> -> tensor<4x4xf32>
    tt.return %res : tensor<4x4xf32>
  }
}
