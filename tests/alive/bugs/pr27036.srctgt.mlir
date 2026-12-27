// Ported from Alive2: alive-tv/bugs/pr27036.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i26, %y: i26) -> f32 {
    %c1 = arith.constant -25034805 : i26
    %c2 = arith.constant 14942208 : i26
    %xx = arith.ori %x, %c1 : i26
    %yy = arith.andi %y, %c2 : i26
    %t0 = arith.sitofp %xx : i26 to f32
    %t1 = arith.sitofp %yy : i26 to f32
    %rr = arith.addf %t0, %t1 : f32
    tt.return %rr : f32
  }
  tt.func public @tgt(%x: i26, %y: i26) -> f32 {
    %c1 = arith.constant -25034805 : i26
    %c2 = arith.constant 14942208 : i26
    %xx = arith.ori %x, %c1 : i26
    %yy = arith.andi %y, %c2 : i26
    %addconv = arith.addi %xx, %yy overflow<nsw> : i26
    %rr = arith.sitofp %addconv : i26 to f32
    tt.return %rr : f32
  }
}
