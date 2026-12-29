// Upstream Triton executable test: python/test/unit/language/test_core.py (test_chained_reductions)
// Verifies 3D transpose + chained reductions across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[1, 2, 3, 4, 5, 6, 7, 8]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000010, #x00000014]
module {
  tt.func public @chained_red_3d(%x: tensor<2x2x2xi32>) -> tensor<2xi32> {
    %p = tt.trans %x {order = array<i32: 2, 0, 1>} : tensor<2x2x2xi32> -> tensor<2x2x2xi32>
    %r0 = "tt.reduce"(%p) <{axis = 2 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %r1 = "tt.reduce"(%r0) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2xi32>) -> tensor<2xi32>
    tt.return %r1 : tensor<2xi32>
  }
}
