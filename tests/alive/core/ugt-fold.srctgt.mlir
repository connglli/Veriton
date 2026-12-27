// Ported from Alive2: alive-tv/ugt-fold.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%L: i72) -> i1 {
    %c = arith.constant 18446744073709551615 : i72
    %ugt = arith.cmpi ugt, %L, %c : i72
    tt.return %ugt : i1
  }
  tt.func public @tgt(%L: i72) -> i1 {
    %t = arith.constant true
    tt.return %t : i1
  }
}
