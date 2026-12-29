// Upstream Triton executable regression: python/test/unit/language/test_random.py
// (test_rand_limits, issue #10597).
// Verifies uint_to_uniform_float([INT32_MIN, INT32_MAX]) returns identical values
// strictly below 1.0 (0x3f7fffff = 1 - eps/2) across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[-2147483648, 2147483647]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x7e #b11111111111111111111111), (fp #b0 #x7e #b11111111111111111111111)]
module {
  tt.func public @uint_to_uniform_float(%x: tensor<2xi32>) -> tensor<2xf32> {
    %zero = arith.constant dense<0> : tensor<2xi32>
    %neg1 = arith.constant dense<-1> : tensor<2xi32>
    %scale = arith.constant dense<4.6566126E-10> : tensor<2xf32>
    %lt = arith.cmpi slt, %x, %zero : tensor<2xi32>
    %inv = arith.xori %x, %neg1 : tensor<2xi32>
    %folded = arith.select %lt, %inv, %x : tensor<2xi1>, tensor<2xi32>
    %f = arith.sitofp %folded : tensor<2xi32> to tensor<2xf32>
    %out = arith.mulf %f, %scale : tensor<2xf32>
    tt.return %out : tensor<2xf32>
  }
}
