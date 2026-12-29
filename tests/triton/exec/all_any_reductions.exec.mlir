// Upstream Triton executable test: python/test/unit/language/test_standard.py (test_all_any_reduction)
// Verifies 2D all/any boolean reductions along axes 0 and 1 across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[1,1,0,1,0,0,1,1]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#b0, #b0, #b0, #b1]
// CHECK: ret_1 = [#b1, #b1, #b1, #b1]
// CHECK: ret_2 = [#b0, #b0]
// CHECK: ret_3 = [#b1, #b1]
module {
  tt.func public @all_any_2d(%x: tensor<2x4xi1>) -> (tensor<4xi1>, tensor<4xi1>, tensor<2xi1>, tensor<2xi1>) {
    %all0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.andi %a, %b : i1
      tt.reduce.return %r : i1
    }) : (tensor<2x4xi1>) -> tensor<4xi1>
    %any0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.ori %a, %b : i1
      tt.reduce.return %r : i1
    }) : (tensor<2x4xi1>) -> tensor<4xi1>
    %all1 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.andi %a, %b : i1
      tt.reduce.return %r : i1
    }) : (tensor<2x4xi1>) -> tensor<2xi1>
    %any1 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.ori %a, %b : i1
      tt.reduce.return %r : i1
    }) : (tensor<2x4xi1>) -> tensor<2xi1>
    tt.return %all0, %any0, %all1, %any1 : tensor<4xi1>, tensor<4xi1>, tensor<2xi1>, tensor<2xi1>
  }
}
