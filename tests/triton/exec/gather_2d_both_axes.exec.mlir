// Upstream Triton executable test: python/test/unit/language/test_core.py (test_gather)
// Verifies 2D tt.gather along axis 0 and axis 1, plus OOB index poison detection
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[10, 20, 30, 40]" --arg=1="[1, 0, 0, 1]" --arg=2="[1, 2, 0, 1]"
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
// CHECK: ret_0 = [#x0000001e, #x00000014, #x0000000a, #x00000028]
// CHECK: ret_1 = [#x00000014, poison, #x0000001e, #x00000028]
module {
  tt.func public @gather_axes(%src: tensor<2x2xi32>, %idx0: tensor<2x2xi32>, %idx1: tensor<2x2xi32>) -> (tensor<2x2xi32>, tensor<2x2xi32>) {
    %g0 = tt.gather %src[%idx0] {axis = 0 : i32} : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
    %g1 = tt.gather %src[%idx1] {axis = 1 : i32} : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
    tt.return %g0, %g1 : tensor<2x2xi32>, tensor<2x2xi32>
  }
}
