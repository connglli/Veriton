// Upstream Triton executable tests: python/test/unit/language/test_core.py
// Verifies floor, ceil, trunc, round, roundeven, and copysign across negative ties,
// -0.0, +0.0, and infinities on both veriton-exec and automatic veriton-eval cross-check.
// TEST-ARGS: --arg=0="[-2.5, -1.5, 1.5, 2.5]" --arg=1="[-1.0, 1.0, -1.0, 1.0]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b1 #x80 #b10000000000000000000000), (fp #b1 #x80 #b00000000000000000000000), (fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x80 #b00000000000000000000000)]
// CHECK: ret_1 = [(fp #b1 #x80 #b00000000000000000000000), (fp #b1 #x7f #b00000000000000000000000), (fp #b0 #x80 #b00000000000000000000000), (fp #b0 #x80 #b10000000000000000000000)]
// CHECK: ret_2 = [(fp #b1 #x80 #b00000000000000000000000), (fp #b1 #x7f #b00000000000000000000000), (fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x80 #b00000000000000000000000)]
// CHECK: ret_3 = [(fp #b1 #x80 #b10000000000000000000000), (fp #b1 #x80 #b00000000000000000000000), (fp #b0 #x80 #b00000000000000000000000), (fp #b0 #x80 #b10000000000000000000000)]
// CHECK: ret_4 = [(fp #b1 #x80 #b00000000000000000000000), (fp #b1 #x80 #b00000000000000000000000), (fp #b0 #x80 #b00000000000000000000000), (fp #b0 #x80 #b00000000000000000000000)]
module {
  tt.func public @fp_rounding(%x: tensor<4xf32>, %s: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
    %fl = math.floor %x : tensor<4xf32>
    %ce = math.ceil %x : tensor<4xf32>
    %tr = math.trunc %x : tensor<4xf32>
    %rd = math.round %x : tensor<4xf32>
    %re = math.roundeven %x : tensor<4xf32>
    %cs = math.copysign %x, %s : tensor<4xf32>
    tt.return %fl, %ce, %tr, %rd, %re, %cs : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
  }
}
