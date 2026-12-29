// Upstream Triton executable test: python/test/unit/language/test_core.py & test_standard.py
// Verifies all 7 integer division/remainder ops on signed & unsigned edge operands
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[-7, 7, -7, 0]" --arg=1="[2, -2, -2, 3]" --arg=2="[0xffffffff, 10, 0, 7]" --arg=3="[8, 3, 5, 7]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#xfffffffd, #xfffffffd, #x00000003, #x00000000]
// CHECK: ret_1 = [#xffffffff, #x00000001, #xffffffff, #x00000000]
// CHECK: ret_2 = [#xfffffffc, #xfffffffc, #x00000003, #x00000000]
// CHECK: ret_3 = [#xfffffffd, #xfffffffd, #x00000004, #x00000000]
// CHECK: ret_4 = [#x1fffffff, #x00000003, #x00000000, #x00000001]
// CHECK: ret_5 = [#x00000007, #x00000001, #x00000000, #x00000000]
// CHECK: ret_6 = [#x20000000, #x00000004, #x00000000, #x00000001]
module {
  tt.func public @all_int_divrem(
      %sa: tensor<4xi32>, %sb: tensor<4xi32>,
      %ua: tensor<4xi32>, %ub: tensor<4xi32>)
      -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
    %r0 = arith.divsi %sa, %sb : tensor<4xi32>
    %r1 = arith.remsi %sa, %sb : tensor<4xi32>
    %r2 = arith.floordivsi %sa, %sb : tensor<4xi32>
    %r3 = arith.ceildivsi %sa, %sb : tensor<4xi32>
    %r4 = arith.divui %ua, %ub : tensor<4xi32>
    %r5 = arith.remui %ua, %ub : tensor<4xi32>
    %r6 = arith.ceildivui %ua, %ub : tensor<4xi32>
    tt.return %r0, %r1, %r2, %r3, %r4, %r5, %r6 : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
  }
}
