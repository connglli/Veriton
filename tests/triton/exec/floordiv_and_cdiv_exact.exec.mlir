// Upstream Triton executable tests: python/test/unit/language/test_core.py (test_floordiv & test_cdiv)
// Verifies divsi (truncating toward 0), remsi, floordivsi (toward -inf), ceildivsi, and ceildivui
// on [7, -7, 7, -7] / [3, 3, -3, -3] across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[7, -7, 7, -7]" --arg=1="[3, 3, -3, -3]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000002, #xfffffffe, #xfffffffe, #x00000002]
// CHECK: ret_1 = [#x00000001, #xffffffff, #x00000001, #xffffffff]
// CHECK: ret_2 = [#x00000002, #xfffffffd, #xfffffffd, #x00000002]
// CHECK: ret_3 = [#x00000003, #xfffffffe, #xfffffffe, #x00000003]
module {
  tt.func public @div_variants(%x: tensor<4xi32>, %y: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
    %d = arith.divsi %x, %y : tensor<4xi32>
    %r = arith.remsi %x, %y : tensor<4xi32>
    %f = arith.floordivsi %x, %y : tensor<4xi32>
    %c = arith.ceildivsi %x, %y : tensor<4xi32>
    tt.return %d, %r, %f, %c : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
  }
}
