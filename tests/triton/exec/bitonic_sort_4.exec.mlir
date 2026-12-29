// Upstream Triton executable test: python/test/unit/language/test_standard.py (test_sort)
// Bitonic compare-and-swap sort network on tensor<4xi32> verified via veriton-exec + veriton-eval.
// TEST-ARGS: --arg=0="[30, -5, 12, 7]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#xfffffffb, #x00000007, #x0000000c, #x0000001e]
module {
  tt.func public @bitonic_sort_4(%x: tensor<4xi32>) -> tensor<4xi32> {
    // Stage 1: sort pairs (0,1) ascending and (2,3) descending
    %p1 = tt.reshape %x : tensor<4xi32> -> tensor<2x2xi32>
    %lo1, %hi1 = tt.split %p1 : tensor<2x2xi32> -> tensor<2xi32>
    %min1 = arith.minsi %lo1, %hi1 : tensor<2xi32>
    %max1 = arith.maxsi %lo1, %hi1 : tensor<2xi32>
    %dir1 = arith.constant dense<[true, false]> : tensor<2xi1>
    %a1 = arith.select %dir1, %min1, %max1 : tensor<2xi1>, tensor<2xi32>
    %b1 = arith.select %dir1, %max1, %min1 : tensor<2xi1>, tensor<2xi32>
    %j1 = tt.join %a1, %b1 : tensor<2xi32> -> tensor<2x2xi32>
    // Stage 2: compare stride 2 ascending
    %t2 = tt.trans %j1 {order = array<i32: 1, 0>} : tensor<2x2xi32> -> tensor<2x2xi32>
    %u2, %v2 = tt.split %t2 : tensor<2x2xi32> -> tensor<2xi32>
    %min2 = arith.minsi %u2, %v2 : tensor<2xi32>
    %max2 = arith.maxsi %u2, %v2 : tensor<2xi32>
    %j2 = tt.join %min2, %max2 : tensor<2xi32> -> tensor<2x2xi32>
    %t3 = tt.trans %j2 {order = array<i32: 1, 0>} : tensor<2x2xi32> -> tensor<2x2xi32>
    // Stage 3: compare stride 1 ascending
    %u3, %v3 = tt.split %t3 : tensor<2x2xi32> -> tensor<2xi32>
    %min3 = arith.minsi %u3, %v3 : tensor<2xi32>
    %max3 = arith.maxsi %u3, %v3 : tensor<2xi32>
    %j3 = tt.join %min3, %max3 : tensor<2xi32> -> tensor<2x2xi32>
    %out = tt.reshape %j3 : tensor<2x2xi32> -> tensor<4xi32>
    tt.return %out : tensor<4xi32>
  }
}
