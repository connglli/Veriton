// Ported from Alive2: alive-tv/loops/phi5-fail.srctgt.ll
// TEST-ARGS: --unroll=5
// ERROR: Value mismatch
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    cf.br ^loop(%c0, %c0 : i32, i32)
  ^loop(%i: i32, %j: i32):
    %i_next = arith.addi %i, %c1 : i32
    %c = arith.cmpi ne, %i, %c4 : i32
    cf.cond_br %c, ^loop(%i_next, %i : i32, i32), ^exit
  ^exit:
    tt.return %j : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 4 : i32
    tt.return %c : i32
  }
}
