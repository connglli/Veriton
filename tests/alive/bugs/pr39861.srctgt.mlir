// Ported from Alive2: alive-tv/bugs/pr39861.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i8, %y: i8) -> i1 {
    %c255 = arith.constant -1 : i8
    %tmp0 = arith.shrui %c255, %y : i8
    %tmp1 = arith.andi %tmp0, %x : i8
    %ret = arith.cmpi sge, %tmp1, %x : i8
    tt.return %ret : i1
  }
  tt.func public @tgt(%x: i8, %y: i8) -> i1 {
    %c255 = arith.constant -1 : i8
    %tmp0 = arith.shrui %c255, %y : i8
    %v1 = arith.cmpi sge, %tmp0, %x : i8
    tt.return %v1 : i1
  }
}
