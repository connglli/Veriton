// Unsound: shifting by >= bitwidth produces poison even when constant-shift folding is active.
// ERROR: Target is more poisonous than source
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %c32 = arith.constant 32 : i32
    %r = arith.shli %x, %c32 : i32
    tt.return %r : i32
  }
}
