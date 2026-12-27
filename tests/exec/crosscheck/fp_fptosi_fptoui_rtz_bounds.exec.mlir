// Cross-check RTZ-before-range-check on fptoui(-0.25) and OOB fptosi poison.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @fptoui_neg_frac() -> i16 {
    %c = arith.constant -0.25 : f16
    %r = arith.fptoui %c : f16 to i16
    tt.return %r : i16
  }
  tt.func public @fptosi_sym(%x: f16) -> i8 {
    %r = arith.fptosi %x : f16 to i8
    tt.return %r : i8
  }
}
