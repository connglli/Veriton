// Ported from Alive2: alive-tv/bugs/pr32949.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i8) -> i1 {
    %c1 = arith.constant 1 : i8
    %cm1 = arith.constant -1 : i8
    %div1 = arith.divsi %c1, %x : i8
    %div2 = arith.divsi %cm1, %x : i8
    %icmp = arith.cmpi ult, %div1, %div2 : i8
    tt.return %icmp : i1
  }
  tt.func public @tgt(%x: i8) -> i1 {
    %true = arith.constant true
    tt.return %true : i1
  }
}
