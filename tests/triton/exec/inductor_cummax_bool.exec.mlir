// Upstream Triton executable regression: python/test/regression/test_functional_regressions.py
// (test_inductor_cummax_bool).
// Multi-operand tt.scan on (i1, i64) with tie-breaking; verified via veriton-exec
// and automatic veriton-eval witness cross-check on concrete bool input [F, T, F, T, T, F, F, T].
// TEST-ARGS: --arg=0="[0, 1, 0, 1, 1, 0, 0, 1]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#b0, #b1, #b1, #b1, #b1, #b1, #b1, #b1]
// CHECK: ret_1 = [#x0000000000000000, #x0000000000000001, #x0000000000000001, #x0000000000000003, #x0000000000000004, #x0000000000000004, #x0000000000000004, #x0000000000000007]
module {
  tt.func public @cummax_bool(%vals: tensor<8xi1>) -> (tensor<8xi1>, tensor<8xi64>) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %idx = arith.extsi %r : tensor<8xi32> to tensor<8xi64>
    %res:2 = "tt.scan"(%vals, %idx) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: i1, %a1: i64, %b0: i1, %b1: i64):
      %gt = arith.cmpi ugt, %a0, %b0 : i1
      %eq = arith.cmpi eq, %a0, %b0 : i1
      %igt = arith.cmpi sgt, %a1, %b1 : i64
      %tie = arith.andi %eq, %igt : i1
      %take_a = arith.ori %gt, %tie : i1
      %ov = arith.select %take_a, %a0, %b0 : i1
      %oi = arith.select %take_a, %a1, %b1 : i64
      tt.scan.return %ov, %oi : i1, i64
    }) : (tensor<8xi1>, tensor<8xi64>) -> (tensor<8xi1>, tensor<8xi64>)
    tt.return %res#0, %res#1 : tensor<8xi1>, tensor<8xi64>
  }
}
