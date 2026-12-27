// divsi(INT_MIN, -1) is UB; hoisting or introducing divsi by -1 triggers UB on INT_MIN.
// ERROR: Source is more defined than target
// EXPECT-EVAL: CONFIRMED_UB
module {
  tt.func public @src(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %r = arith.subi %c0, %x : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %cn1 = arith.constant -1 : i32
    %r = arith.divsi %x, %cn1 : i32
    tt.return %r : i32
  }
}
