// Ported from Alive2: alive-tv/wide3-fail.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i1000) -> i1000 {
    %c11 = arith.constant 11 : i1000
    %r = arith.addi %x, %c11 : i1000
    tt.return %r : i1000
  }
  tt.func public @tgt(%x: i1000) -> i1000 {
    %cm10 = arith.constant -10 : i1000
    %r = arith.subi %x, %cm10 : i1000
    tt.return %r : i1000
  }
}
