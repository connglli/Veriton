// Ported from Alive2: alive-tv/loops/multi-exit6-fail.srctgt.ll
// TEST-ARGS: --unroll=4
// ERROR: Value mismatch
module {
  tt.func public @src(%a: i8, %b: i1, %c: i1) -> i8 {
    %c0 = arith.constant 0 : i8
    cf.br ^loop(%a : i8)
  ^loop(%x: i8):
    cf.cond_br %c, ^exit(%x : i8), ^body
  ^body:
    cf.cond_br %b, ^loop(%c0 : i8), ^exit(%x : i8)
  ^exit(%y: i8):
    tt.return %y : i8
  }
  tt.func public @tgt(%a: i8, %b: i1, %c: i1) -> i8 {
    %c0 = arith.constant 0 : i8
    cf.br ^loop(%a : i8)
  ^loop(%x: i8):
    cf.cond_br %c, ^exit, ^body
  ^body:
    cf.cond_br %b, ^loop(%c0 : i8), ^exit
  ^exit:
    %c1 = arith.constant 1 : i8
    %y = arith.addi %x, %c1 : i8
    tt.return %y : i8
  }
}
