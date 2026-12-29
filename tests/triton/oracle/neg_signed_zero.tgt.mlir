// Buggy target: (0.0 - x) turns +0.0 into +0.0 instead of -0.0.
module {
  tt.func public @k_neg_signed_zero(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>) {
    %z = arith.constant dense<0.0> : tensor<2xf32>
    %off = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %xbp = tt.splat %X : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
    %xptrs = tt.addptr %xbp, %off : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
    %x = tt.load %xptrs : tensor<2x!tt.ptr<f32>>
    %y = arith.subf %z, %x : tensor<2xf32>
    %ybp = tt.splat %Y : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
    %yptrs = tt.addptr %ybp, %off : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
    tt.store %yptrs, %y : tensor<2x!tt.ptr<f32>>
    tt.return
  }
}
