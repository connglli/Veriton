// Cross-check veriton-exec and veriton-eval on division by non-zero poison divisor UB.
// TEST-ARGS: --check-ub
// CHECK: Status: Always UB
module {
  tt.func public @div_poison(%x: i8) -> i8 {
    %c127 = arith.constant 127 : i8
    %c1 = arith.constant 1 : i8
    %p = arith.addi %c127, %c1 overflow<nsw> : i8
    %q = arith.divsi %x, %p : i8
    tt.return %q : i8
  }
}
