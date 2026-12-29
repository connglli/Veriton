// Upstream Triton executable test: minsi, maxsi, minui, maxui on signed/unsigned boundaries
// Verified across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[-2147483648, -1, 0, 2147483647]" --arg=1="[2147483647, 1, -1, -2147483648]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x80000000, #xffffffff, #xffffffff, #x80000000]
// CHECK: ret_1 = [#x7fffffff, #x00000001, #x00000000, #x7fffffff]
// CHECK: ret_2 = [#x7fffffff, #x00000001, #x00000000, #x7fffffff]
// CHECK: ret_3 = [#x80000000, #xffffffff, #xffffffff, #x80000000]
module {
  tt.func public @int_minmax4(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
    %r0 = arith.minsi %a, %b : tensor<4xi32>
    %r1 = arith.maxsi %a, %b : tensor<4xi32>
    %r2 = arith.minui %a, %b : tensor<4xi32>
    %r3 = arith.maxui %a, %b : tensor<4xi32>
    tt.return %r0, %r1, %r2, %r3 : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
  }
}
