// slt vs ult differ on negative integers.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%a: i32, %b: i32) -> i1 {
    %c = arith.cmpi slt, %a, %b : i32
    tt.return %c : i1
  }
  tt.func public @tgt(%a: i32, %b: i32) -> i1 {
    %c = arith.cmpi ult, %a, %b : i32
    tt.return %c : i1
  }
}
