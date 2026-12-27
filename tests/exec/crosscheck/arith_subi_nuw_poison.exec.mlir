// Cross-check veriton-exec and veriton-eval on subi nuw underflow poison.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @subi_nuw(%x: i16, %y: i16) -> i16 {
    %r = arith.subi %x, %y overflow<nuw> : i16
    tt.return %r : i16
  }
}
