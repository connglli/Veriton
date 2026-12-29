// Upstream Triton executable test: python/test/unit/language/test_core.py (int8 dot)
// Verifies signed i8 * i8 -> i32 tt.dot with negative entries across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[-2, 3, 4, -5]" --arg=1="[6, -1, -2, 7]" --arg=2="[10, 20, 30, 40]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#xfffffff8, #x0000002b, #x00000040, #x00000001]
module {
  tt.func public @dot_i8(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>, %acc: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %c = tt.dot %a, %b, %acc : tensor<2x2xi8> * tensor<2x2xi8> -> tensor<2x2xi32>
    tt.return %c : tensor<2x2xi32>
  }
}
