// Ported from Alive2: alive-tv/wide2-fail.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i255) -> i255 {
    %c0 = arith.constant 0 : i255
    %r = arith.subi %c0, %x : i255
    tt.return %r : i255
  }
  tt.func public @tgt(%x: i255) -> i255 {
    %cm7 = arith.constant -7 : i255
    %r = arith.muli %x, %cm7 : i255
    tt.return %r : i255
  }
}
