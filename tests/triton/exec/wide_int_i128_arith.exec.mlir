// Upstream Triton executable test: wide 128-bit integer arithmetic & division in veriton-exec
// SKIP-EVAL-CROSSCHECK
// TEST-ARGS: --arg=0=0x10000000000000000 --arg=1=0xffffffffffffffff
// CHECK: Status: UB-free
// CHECK: ret_0 = #x0000000000000001ffffffffffffffff
// CHECK: ret_1 = #x00000000000000000000000000000001
module {
  tt.func public @wide_i128(%a: i128, %b: i128) -> (i128, i128) {
    %s = arith.addi %a, %b : i128
    %d = arith.subi %a, %b : i128
    tt.return %s, %d : i128, i128
  }
}
