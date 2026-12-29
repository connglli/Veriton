// Upstream Triton executable regression: python/test/unit/language/test_core.py
// (test_int1_bin_op_wraparound, issue #10919).
// Verifies symbolic veriton-exec + automatic veriton-eval witness cross-check
// on i1 add/sub wraparound mod 2 (true + true == false, true - true == false).
// TEST-ARGS: --arg=0="[0,0,1,1]" --arg=1="[0,1,0,1]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#b0, #b1, #b1, #b0]
// CHECK: ret_1 = [#b0, #b1, #b1, #b0]
module {
  tt.func public @int1_add_sub(%x: tensor<4xi1>, %y: tensor<4xi1>) -> (tensor<4xi1>, tensor<4xi1>) {
    %a = arith.addi %x, %y : tensor<4xi1>
    %s = arith.subi %x, %y : tensor<4xi1>
    tt.return %a, %s : tensor<4xi1>, tensor<4xi1>
  }
}
