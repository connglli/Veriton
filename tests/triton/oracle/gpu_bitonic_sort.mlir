// Upstream Triton executable test: python/test/unit/language/test_standard.py (test_sort)
// Live GPU vs veriton-eval bit-exact cross-check on a 4-element bitonic sort network.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:30,-5,12,7 --arg=1=buf:i32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_bitonic_sort_4(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ib = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x = tt.load %ip : tensor<4x!tt.ptr<i32>>
    %p1 = tt.reshape %x : tensor<4xi32> -> tensor<2x2xi32>
    %lo1, %hi1 = tt.split %p1 : tensor<2x2xi32> -> tensor<2xi32>
    %min1 = arith.minsi %lo1, %hi1 : tensor<2xi32>
    %max1 = arith.maxsi %lo1, %hi1 : tensor<2xi32>
    %dir1 = arith.constant dense<[true, false]> : tensor<2xi1>
    %a1 = arith.select %dir1, %min1, %max1 : tensor<2xi1>, tensor<2xi32>
    %b1 = arith.select %dir1, %max1, %min1 : tensor<2xi1>, tensor<2xi32>
    %j1 = tt.join %a1, %b1 : tensor<2xi32> -> tensor<2x2xi32>
    %t2 = tt.trans %j1 {order = array<i32: 1, 0>} : tensor<2x2xi32> -> tensor<2x2xi32>
    %u2, %v2 = tt.split %t2 : tensor<2x2xi32> -> tensor<2xi32>
    %min2 = arith.minsi %u2, %v2 : tensor<2xi32>
    %max2 = arith.maxsi %u2, %v2 : tensor<2xi32>
    %j2 = tt.join %min2, %max2 : tensor<2xi32> -> tensor<2x2xi32>
    %t3 = tt.trans %j2 {order = array<i32: 1, 0>} : tensor<2x2xi32> -> tensor<2x2xi32>
    %u3, %v3 = tt.split %t3 : tensor<2x2xi32> -> tensor<2xi32>
    %min3 = arith.minsi %u3, %v3 : tensor<2xi32>
    %max3 = arith.maxsi %u3, %v3 : tensor<2xi32>
    %j3 = tt.join %min3, %max3 : tensor<2xi32> -> tensor<2x2xi32>
    %out = tt.reshape %j3 : tensor<2x2xi32> -> tensor<4xi32>
    %ob = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %out : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
