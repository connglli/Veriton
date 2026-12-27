// Cross-check veriton-exec and veriton-eval on shrui exact poison.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @shrui_exact(%x: i8) -> i8 {
    %c1 = arith.constant 1 : i8
    %r = arith.shrui %x, %c1 exact : i8
    tt.return %r : i8
  }
}
