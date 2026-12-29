// Upstream Triton executable test: python/test/unit/language/test_core.py (test_fdiv_ieee_rounding)
// Checks tt.precise_divf and arith.divf bit-for-bit across finite, zero, inf, and NaN operands.
// TEST-ARGS: --arg=0="[1.0, -3.0, 1.0, 0.0]" --arg=1="[3.0, 2.0, 0.0, 0.0]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x7d #b01010101010101010101011), (fp #b1 #x7f #b10000000000000000000000), (_ +oo 8 24), (_ NaN 8 24)]
// CHECK: ret_1 = [(fp #b0 #x7d #b01010101010101010101011), (fp #b1 #x7f #b10000000000000000000000), (_ +oo 8 24), (_ NaN 8 24)]
module {
  tt.func public @fdiv_ieee_vs_rn(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %a = tt.precise_divf %x, %y : tensor<4xf32>
    %b = arith.divf %x, %y : tensor<4xf32>
    tt.return %a, %b : tensor<4xf32>, tensor<4xf32>
  }
}
