// Upstream Triton executable regression: python/test/unit/language/test_random.py
// (test_rand_limits, issue #10597, int64).
// Verifies uint_to_uniform_float([INT64_MIN, INT64_MAX]) returns identical values
// strictly below 1.0 in float64 across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[-9223372036854775808, 9223372036854775807]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #b01111111110 #xfffffffffffff), (fp #b0 #b01111111110 #xfffffffffffff)]
module {
  tt.func public @rand_limits_i64(%x: tensor<2xi64>) -> tensor<2xf64> {
    %zero = arith.constant dense<0> : tensor<2xi64>
    %neg1 = arith.constant dense<-1> : tensor<2xi64>
    %scale = arith.constant dense<1.0842021724855043E-19> : tensor<2xf64>
    %lt = arith.cmpi slt, %x, %zero : tensor<2xi64>
    %inv = arith.xori %x, %neg1 : tensor<2xi64>
    %folded = arith.select %lt, %inv, %x : tensor<2xi1>, tensor<2xi64>
    %f = arith.sitofp %folded : tensor<2xi64> to tensor<2xf64>
    %out = arith.mulf %f, %scale : tensor<2xf64>
    tt.return %out : tensor<2xf64>
  }
}
