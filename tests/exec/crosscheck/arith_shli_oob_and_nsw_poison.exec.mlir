// Cross-check veriton-exec and veriton-eval on shli shift-amount and nsw poison.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @shli_nsw(%x: i8, %s: i8) -> i8 {
    %r = arith.shli %x, %s overflow<nsw> : i8
    tt.return %r : i8
  }
}
