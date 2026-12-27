// Ported from Alive2: alive-tv/bugs/pr23675.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: i4) -> i4 {
    %cm2 = arith.constant -2 : i4
    %c3 = arith.constant 3 : i4
    %v13 = arith.muli %cm2, %x overflow<nsw> : i4
    %v14 = arith.addi %v13, %c3 : i4
    tt.return %v14 : i4
  }
  tt.func public @tgt(%x: i4) -> i4 {
    %c2 = arith.constant 2 : i4
    %c3 = arith.constant 3 : i4
    %v13 = arith.muli %x, %c2 overflow<nsw> : i4
    %v14 = arith.subi %c3, %v13 : i4
    tt.return %v14 : i4
  }
}
