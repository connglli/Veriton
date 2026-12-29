// Upstream Triton regression: adding nuw to arith.shli produces poison when 1-bits are shifted out.
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.shli %x, %c1 : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.shli %x, %c1 overflow<nuw> : i32
    tt.return %r : i32
  }
}
