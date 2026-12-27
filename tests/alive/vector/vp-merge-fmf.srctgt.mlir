// Ported from Alive2: alive-tv/vector/vp-merge-fmf.srctgt.ll
// TEST-ARGS: --allow-poison-input
// Merging an nnan-poisoned NaN vector with %b is refined by %b.
module {
  tt.func public @src(%m: tensor<2xi1>, %b: tensor<2xf32>) -> tensor<2xf32> {
    %z = arith.constant dense<0.0> : tensor<2xf32>
    %nan = arith.divf %z, %z : tensor<2xf32>
    %nnan_val = arith.addf %nan, %z fastmath<nnan> : tensor<2xf32>
    %r = arith.select %m, %nnan_val, %b : tensor<2xi1>, tensor<2xf32>
    tt.return %r : tensor<2xf32>
  }
  tt.func public @tgt(%m: tensor<2xi1>, %b: tensor<2xf32>) -> tensor<2xf32> {
    tt.return %b : tensor<2xf32>
  }
}
