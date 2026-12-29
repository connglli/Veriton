// Upstream Triton regression: python/test/unit/language/test_standard.py (test_max_propagate_nan)
// PropagateNan.ALL (arith.maximumf) must propagate NaNs; lowering to arith.maxnumf drops NaNs.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4x4xf32>) -> tensor<4xf32> {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maximumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func public @tgt(%x: tensor<4x4xf32>) -> tensor<4xf32> {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
}
