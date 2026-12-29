// Upstream Triton executable test: python/test/unit/language/test_core.py (test_dot_multidim)
// Verifies 3D batched tt.dot with transposed LHS across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[1, 2, 3, 4, 2, 0, 1, 3]" --arg=1="[1, 0, 0, 1, 1, 2, 3, 4]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000001, #x00000003, #x00000002, #x00000004, #x00000005, #x00000008, #x00000009, #x0000000c]
module {
  tt.func public @dot_3d(%a: tensor<2x2x2xi8>, %b: tensor<2x2x2xi8>) -> tensor<2x2x2xi32> {
    %z = arith.constant dense<0> : tensor<2x2x2xi32>
    %at = tt.trans %a {order = array<i32: 0, 2, 1>} : tensor<2x2x2xi8> -> tensor<2x2x2xi8>
    %c = tt.dot %at, %b, %z : tensor<2x2x2xi8> * tensor<2x2x2xi8> -> tensor<2x2x2xi32>
    tt.return %c : tensor<2x2x2xi32>
  }
}
