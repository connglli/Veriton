// Ported from Alive2: alive-tv/bugs/pr43802.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%arg: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %imin = arith.constant -2147483648 : i32
    %tmp = arith.subi %c0, %arg overflow<nsw> : i32
    %tmp1 = arith.cmpi eq, %arg, %imin : i32
    cf.cond_br %tmp1, ^bb2, ^bb3(%tmp : i32)
  ^bb2:
    cf.br ^bb3(%imin : i32)
  ^bb3(%tmp4: i32):
    tt.return %tmp4 : i32
  }
  tt.func public @tgt(%arg: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %imin = arith.constant -2147483648 : i32
    %tmp = arith.subi %c0, %arg overflow<nsw> : i32
    %tmp1 = arith.cmpi eq, %arg, %imin : i32
    cf.cond_br %tmp1, ^bb2, ^bb3
  ^bb2:
    cf.br ^bb3
  ^bb3:
    tt.return %tmp : i32
  }
}
