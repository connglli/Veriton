// Upstream Triton regression: test/Triton/combine.mlir (@test_combine_broadcast_mul_reduce_extra_broadcast)
// Broadcast+mul+reduce with extra broadcast along K (from dim=1 to K=4) must not be
// folded into a raw tt.dot with mismatched contraction operands.
// TEST-ARGS: --concrete-precheck
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<2x1xf32>, %b: tensor<1x2xf32>) -> tensor<2x2xf32> {
    %ae = tt.expand_dims %a {axis = 2 : i32} : tensor<2x1xf32> -> tensor<2x1x1xf32>
    %ab = tt.broadcast %ae : tensor<2x1x1xf32> -> tensor<2x4x2xf32>
    %be = tt.expand_dims %b {axis = 0 : i32} : tensor<1x2xf32> -> tensor<1x1x2xf32>
    %bb = tt.broadcast %be : tensor<1x1x2xf32> -> tensor<2x4x2xf32>
    %prod = arith.mulf %ab, %bb : tensor<2x4x2xf32>
    %res = "tt.reduce"(%prod) <{axis = 1 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %y : f32
      tt.reduce.return %s : f32
    }) : (tensor<2x4x2xf32>) -> tensor<2x2xf32>
    tt.return %res : tensor<2x2xf32>
  }

  tt.func public @tgt(%a: tensor<2x1xf32>, %b: tensor<1x2xf32>) -> tensor<2x2xf32> {
    %zero = arith.constant dense<0.0> : tensor<2x2xf32>
    %res = tt.dot %a, %b, %zero, inputPrecision = ieee : tensor<2x1xf32> * tensor<1x2xf32> -> tensor<2x2xf32>
    tt.return %res : tensor<2x2xf32>
  }
}
