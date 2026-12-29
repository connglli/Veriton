// Upstream Triton regression: adding nsw to arith.trunci produces poison when high bits differ from sign bit.
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: i32) -> i8 {
    %r = arith.trunci %x : i32 to i8
    tt.return %r : i8
  }

  tt.func public @tgt(%x: i32) -> i8 {
    %r = arith.trunci %x overflow<nsw> : i32 to i8
    tt.return %r : i8
  }
}
