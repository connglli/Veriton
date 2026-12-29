// Upstream Triton regression: adding exact to arith.shrsi produces poison when low 1-bits are shifted out.
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.shrsi %x, %c1 : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.shrsi %x, %c1 exact : i32
    tt.return %r : i32
  }
}
