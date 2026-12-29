// Upstream Triton regression: fastmath<nnan> flag introduction on arith.addf
// Adding fastmath<nnan> when NaN inputs are possible introduces poison.
// ERROR: Target is more poisonous
module {
  tt.func public @src(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %r = arith.addf %a, %b : tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func public @tgt(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %r = arith.addf %a, %b fastmath<nnan> : tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
}
