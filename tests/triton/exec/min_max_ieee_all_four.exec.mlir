// Upstream Triton executable test: python/test/unit/language/test_standard.py (test_maximum_minium)
// Verifies minimumf, maximumf, minnumf, and maxnumf on (-0.0, +0.0) and NaN pairs
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[-0.0, nan, 1.0, -inf]" --arg=1="[0.0, 1.0, nan, inf]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(_ -zero 8 24), (_ NaN 8 24), (_ NaN 8 24), (_ -oo 8 24)]
// CHECK: ret_1 = [(_ +zero 8 24), (_ NaN 8 24), (_ NaN 8 24), (_ +oo 8 24)]
// CHECK: ret_2 = [(_ -zero 8 24), (fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x7f #b00000000000000000000000), (_ -oo 8 24)]
// CHECK: ret_3 = [(_ +zero 8 24), (fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x7f #b00000000000000000000000), (_ +oo 8 24)]
module {
  tt.func public @ieee_minmax4(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
    %r0 = arith.minimumf %a, %b : tensor<4xf32>
    %r1 = arith.maximumf %a, %b : tensor<4xf32>
    %r2 = arith.minnumf %a, %b : tensor<4xf32>
    %r3 = arith.maxnumf %a, %b : tensor<4xf32>
    tt.return %r0, %r1, %r2, %r3 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
  }
}
