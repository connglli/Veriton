// Cross-check veriton-exec and veriton-eval on trunci nsw and nuw poison.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @trunci_nsw(%x: i16) -> i8 {
    %r = arith.trunci %x overflow<nsw> : i16 to i8
    tt.return %r : i8
  }
  tt.func public @trunci_nuw(%x: i16) -> i8 {
    %r = arith.trunci %x overflow<nuw> : i16 to i8
    tt.return %r : i8
  }
}
