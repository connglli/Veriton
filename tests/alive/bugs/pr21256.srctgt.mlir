// Ported from Alive2: alive-tv/bugs/pr21256.srctgt.ll
// ERROR: Source is more defined than target
module {
  tt.func public @src(%X: i8, %Op0: i8) -> i8 {
    %c0 = arith.constant 0 : i8
    %Op1 = arith.subi %c0, %X : i8
    %r = arith.remsi %Op0, %Op1 : i8
    tt.return %r : i8
  }
  tt.func public @tgt(%X: i8, %Op0: i8) -> i8 {
    %r = arith.remsi %Op0, %X : i8
    tt.return %r : i8
  }
}
