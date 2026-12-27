// Ported from Alive2: alive-tv/loops/exit-phi-fail.srctgt.ll
// TEST-ARGS: --unroll=2 --allow-poison-input
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%c: i1, %a: i8, %b: i8) -> i8 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    cf.cond_br %c, ^exit(%a : i8), ^for_cond(%c0 : i32)
  ^for_cond(%i: i32):
    %cmp = arith.cmpi slt, %i, %c2 : i32
    cf.cond_br %cmp, ^for_body, ^exit(%b : i8)
  ^for_body:
    %inc = arith.addi %i, %c1 : i32
    cf.br ^for_cond(%inc : i32)
  ^exit(%r: i8):
    tt.return %r : i8
  }
  tt.func public @tgt(%c: i1, %a: i8, %b: i8) -> i8 {
    %r = arith.select %c, %b, %a : i8
    tt.return %r : i8
  }
}
