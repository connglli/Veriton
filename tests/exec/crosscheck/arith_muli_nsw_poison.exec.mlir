// Cross-check veriton-exec and veriton-eval on muli nsw overflow poison.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @muli_nsw(%x: i8, %y: i8) -> i8 {
    %r = arith.muli %x, %y overflow<nsw> : i8
    tt.return %r : i8
  }
}
