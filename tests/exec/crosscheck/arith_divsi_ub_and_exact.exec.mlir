// Cross-check ALL THREE witnesses (defined, UB, poison return) in one function.
// TEST-ARGS: --check-ub --check-poison
// CHECK: Status: UB reachable
// CHECK: Return poison: reachable
module {
  tt.func public @divsi_exact(%x: i8, %y: i8) -> i8 {
    %q = arith.divsi %x, %y exact : i8
    tt.return %q : i8
  }
}
