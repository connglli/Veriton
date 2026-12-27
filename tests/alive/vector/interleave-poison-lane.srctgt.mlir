// Ported from Alive2: alive-tv/vector/interleave/poison-lane.srctgt.ll
// TEST-ARGS: --allow-poison-input
// A poison lane only affects the matching output lane.
module {
  tt.func public @src(%v: tensor<4xi32>) -> tensor<2xi32> {
    %p = ub.poison : tensor<4xi32>
    %m = arith.constant dense<[true, false, false, false]> : tensor<4xi1>
    %vp = arith.select %m, %p, %v : tensor<4xi1>, tensor<4xi32>
    %r = tt.reshape %vp : tensor<4xi32> -> tensor<2x2xi32>
    %even, %odd = tt.split %r : tensor<2x2xi32> -> tensor<2xi32>
    tt.return %odd : tensor<2xi32>
  }
  tt.func public @tgt(%v: tensor<4xi32>) -> tensor<2xi32> {
    %r = tt.reshape %v : tensor<4xi32> -> tensor<2x2xi32>
    %even, %odd = tt.split %r : tensor<2x2xi32> -> tensor<2xi32>
    tt.return %odd : tensor<2xi32>
  }
}
