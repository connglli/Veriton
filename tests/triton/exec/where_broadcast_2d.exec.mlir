// Upstream Triton executable test: python/test/unit/language/test_core.py (test_where_broadcast)
// Broadcasts 2x1 condition and 1x4 values to 2x4 select across veriton-exec + veriton-eval.
// TEST-ARGS: --arg=0="[1, 0]" --arg=1="[10, 20, 30, 40]" --arg=2="[-1, -2, -3, -4]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x0000000a, #x00000014, #x0000001e, #x00000028, #xffffffff, #xfffffffe, #xfffffffd, #xfffffffc]
module {
  tt.func public @where_broadcast_2d(%cond: tensor<2xi1>, %a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<2x4xi32> {
    %ce = tt.expand_dims %cond {axis = 1 : i32} : tensor<2xi1> -> tensor<2x1xi1>
    %cb = tt.broadcast %ce : tensor<2x1xi1> -> tensor<2x4xi1>
    %ae = tt.expand_dims %a {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %ab = tt.broadcast %ae : tensor<1x4xi32> -> tensor<2x4xi32>
    %be = tt.expand_dims %b {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %bb = tt.broadcast %be : tensor<1x4xi32> -> tensor<2x4xi32>
    %out = arith.select %cb, %ab, %bb : tensor<2x4xi1>, tensor<2x4xi32>
    tt.return %out : tensor<2x4xi32>
  }
}
