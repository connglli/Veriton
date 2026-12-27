// Regression test: dividing by a non-zero poison divisor (e.g. from nsw overflow) is immediate UB.
// ERROR: Source is more defined than target
// EXPECT-EVAL: CONFIRMED_UB: division by poison
module {
  tt.func @src(%x: i8) -> i8 {
    %c0 = arith.constant 0 : i8
    tt.return %c0 : i8
  }
  tt.func @tgt(%x: i8) -> i8 {
    %c127 = arith.constant 127 : i8
    %c1 = arith.constant 1 : i8
    %p = arith.addi %c127, %c1 overflow<nsw> : i8
    %q = arith.divsi %x, %p : i8
    tt.return %q : i8
  }
}
