// Upstream Triton regression: adding exact to arith.divsi produces poison on non-exact quotients.
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: i32) -> i32 {
    %c2 = arith.constant 2 : i32
    %r = arith.divsi %x, %c2 : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %c2 = arith.constant 2 : i32
    %r = arith.divsi %x, %c2 exact : i32
    tt.return %r : i32
  }
}
