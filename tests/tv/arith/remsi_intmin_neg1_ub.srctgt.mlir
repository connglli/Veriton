// remsi(INT_MIN, -1) is UB even though mathematical remainder is 0.
// ERROR: Source is more defined than target
// EXPECT-EVAL: CONFIRMED_UB
module {
  tt.func public @src(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %cn1 = arith.constant -1 : i32
    %r = arith.remsi %x, %cn1 : i32
    tt.return %r : i32
  }
}
