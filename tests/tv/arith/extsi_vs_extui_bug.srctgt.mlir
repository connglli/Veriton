// Sign-extending vs zero-extending i8 -> i32 differs when high bit is set.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: i8) -> i32 {
    %r = arith.extsi %x : i8 to i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i8) -> i32 {
    %r = arith.extui %x : i8 to i32
    tt.return %r : i32
  }
}
