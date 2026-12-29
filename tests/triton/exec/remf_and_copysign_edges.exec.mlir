// Upstream Triton executable test: arith.remf (C fmod) and math.copysign sign-bit edge cases
// Verified across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[7.5, -7.5, -0.0, 5.0]" --arg=1="[2.0, 2.0, 1.0, -2.0]" --arg=2="[3.0, -3.0, 1.0, 2.0]" --arg=3="[-0.0, 0.0, -inf, inf]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x7f #b10000000000000000000000), (fp #b1 #x7f #b10000000000000000000000), (_ -zero 8 24), (fp #b0 #x7f #b00000000000000000000000)]
// CHECK: ret_1 = [(fp #b1 #x80 #b10000000000000000000000), (fp #b0 #x80 #b10000000000000000000000), (fp #b1 #x7f #b00000000000000000000000), (fp #b0 #x80 #b00000000000000000000000)]
module {
  tt.func public @remf_copysign(%a: tensor<4xf32>, %b: tensor<4xf32>, %x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %r0 = arith.remf %a, %b : tensor<4xf32>
    %r1 = math.copysign %x, %y : tensor<4xf32>
    tt.return %r0, %r1 : tensor<4xf32>, tensor<4xf32>
  }
}
