// Ported from Alive2: alive-tv/vector/vp-merge-poison-2.srctgt.ll
// TEST-ARGS: --allow-poison-input
// Poison mask only taints active lanes (lane 0); lane 1 (evl=1) stays %b[1].
module {
  tt.func public @src(%a: tensor<2xi32>, %b: tensor<2xi32>) -> tensor<2xi32> {
    %p = ub.poison : tensor<2xi32>
    %m0 = arith.constant dense<[true, false]> : tensor<2xi1>
    %r = arith.select %m0, %p, %b : tensor<2xi1>, tensor<2xi32>
    tt.return %r : tensor<2xi32>
  }
  tt.func public @tgt(%a: tensor<2xi32>, %b: tensor<2xi32>) -> tensor<2xi32> {
    %pm = ub.poison : tensor<2xi1>
    %evlmask = arith.constant dense<[true, false]> : tensor<2xi1>
    %f = arith.constant dense<false> : tensor<2xi1>
    %mask = arith.select %evlmask, %pm, %f : tensor<2xi1>, tensor<2xi1>
    %r = arith.select %mask, %a, %b : tensor<2xi1>, tensor<2xi32>
    tt.return %r : tensor<2xi32>
  }
}
