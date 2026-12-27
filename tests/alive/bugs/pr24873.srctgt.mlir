// Ported from Alive2: alive-tv/bugs/pr24873.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%V: i64) -> i1 {
    %c = arith.constant -4611686018427387904 : i64
    %cm1 = arith.constant -1 : i64
    %ashr = arith.shrsi %c, %V : i64
    %icmp = arith.cmpi eq, %ashr, %cm1 : i64
    tt.return %icmp : i1
  }
  tt.func public @tgt(%V: i64) -> i1 {
    %c62 = arith.constant 62 : i64
    %icmp = arith.cmpi eq, %V, %c62 : i64
    tt.return %icmp : i1
  }
}
