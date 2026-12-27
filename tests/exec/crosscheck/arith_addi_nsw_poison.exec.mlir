// Cross-check veriton-exec and veriton-eval on defined + poison return for addi nsw.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @addi_nsw(%x: i8, %y: i8) -> i8 {
    %r = arith.addi %x, %y overflow<nsw> : i8
    tt.return %r : i8
  }
}
