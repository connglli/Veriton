// Inserting tt.assert on false condition makes target trigger UB.
// ERROR: Source is more defined than target
// EXPECT-EVAL: CONFIRMED_UB
module {
  tt.func public @src(%c: i1) -> i32 {
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
  tt.func public @tgt(%c: i1) -> i32 {
    tt.assert %c, "fail" : i1
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
}
