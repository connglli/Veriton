// Regression test: arith.divsi/divui/shrsi/shrui exact flag produces poison on inexact inputs.
// TEST-ARGS: --allow-poison-input
module {
  tt.func @src(%x: i8) -> i8 {
    %c1 = arith.constant 1 : i8
    %s = arith.shrui %x, %c1 exact : i8
    %r = arith.shli %s, %c1 : i8
    tt.return %r : i8
  }
  tt.func @tgt(%x: i8) -> i8 {
    tt.return %x : i8
  }
}
