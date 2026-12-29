// Upstream Triton executable test: python/test/unit/language/test_core.py (test_cat, test_interleave)
// Verifies Triton's tl.cat lowering (join+trans+reshape) and interleave (join+reshape)
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[1, 2, 3, 4]" --arg=1="[10, 20, 30, 40]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000001, #x00000002, #x00000003, #x00000004, #x0000000a, #x00000014, #x0000001e, #x00000028]
// CHECK: ret_1 = [#x00000001, #x0000000a, #x00000002, #x00000014, #x00000003, #x0000001e, #x00000004, #x00000028]
module {
  tt.func public @cat_interleave(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<8xi32>, tensor<8xi32>) {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %jt = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %c = tt.reshape %jt : tensor<2x4xi32> -> tensor<8xi32>
    %il = tt.reshape %j : tensor<4x2xi32> -> tensor<8xi32>
    tt.return %c, %il : tensor<8xi32>, tensor<8xi32>
  }
}
