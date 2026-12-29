// Upstream Triton executable test: python/test/unit/language/test_core.py (linear_recurrence scan)
// Verifies non-commutative 2-operand associative scan (a2*a1, a2*b1 + b2) across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[2, 3, 4, 5]" --arg=1="[1, 2, 3, 4]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000002, #x00000006, #x00000018, #x00000078]
// CHECK: ret_1 = [#x00000001, #x00000005, #x00000017, #x00000077]
module {
  tt.func public @scan_linear_rec(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %ra, %rb = "tt.scan"(%a, %b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a1: i32, %b1: i32, %a2: i32, %b2: i32):
      %na = arith.muli %a2, %a1 : i32
      %p = arith.muli %a2, %b1 : i32
      %nb = arith.addi %p, %b2 : i32
      tt.scan.return %na, %nb : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    tt.return %ra, %rb : tensor<4xi32>, tensor<4xi32>
  }
}
