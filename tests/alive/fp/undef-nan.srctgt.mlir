// Ported from Alive2: alive-tv/fp/undef-nan.srctgt.ll
// Inactive poison lane in second operand is discarded by gather.
module {
  tt.func public @src() -> tensor<2xf16> {
    %z = arith.constant dense<0.000000e+00> : tensor<2xf16>
    %t3 = arith.divf %z, %z : tensor<2xf16>
    %t4 = arith.mulf %z, %z : tensor<2xf16>
    %i0 = arith.constant dense<0> : tensor<1xi32>
    %g3 = tt.gather %t3[%i0] {axis = 0 : i32} : (tensor<2xf16>, tensor<1xi32>) -> tensor<1xf16>
    %g4 = tt.gather %t4[%i0] {axis = 0 : i32} : (tensor<2xf16>, tensor<1xi32>) -> tensor<1xf16>
    %j = tt.join %g3, %g4 : tensor<1xf16> -> tensor<1x2xf16>
    %t5 = tt.reshape %j : tensor<1x2xf16> -> tensor<2xf16>
    tt.return %t5 : tensor<2xf16>
  }
  tt.func public @tgt() -> tensor<2xf16> {
    %z = arith.constant dense<0.000000e+00> : tensor<2xf16>
    %t3 = arith.divf %z, %z : tensor<2xf16>
    %z1 = arith.constant dense<0.000000e+00> : tensor<1xf16>
    %p1 = ub.poison : tensor<1xf16>
    %zp_j = tt.join %z1, %p1 : tensor<1xf16> -> tensor<1x2xf16>
    %zp = tt.reshape %zp_j : tensor<1x2xf16> -> tensor<2xf16>
    %t4 = arith.mulf %z, %zp : tensor<2xf16>
    %i0 = arith.constant dense<0> : tensor<1xi32>
    %g3 = tt.gather %t3[%i0] {axis = 0 : i32} : (tensor<2xf16>, tensor<1xi32>) -> tensor<1xf16>
    %g4 = tt.gather %t4[%i0] {axis = 0 : i32} : (tensor<2xf16>, tensor<1xi32>) -> tensor<1xf16>
    %j = tt.join %g3, %g4 : tensor<1xf16> -> tensor<1x2xf16>
    %t5 = tt.reshape %j : tensor<1x2xf16> -> tensor<2xf16>
    tt.return %t5 : tensor<2xf16>
  }
}
