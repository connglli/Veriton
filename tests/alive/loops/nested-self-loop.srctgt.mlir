// Ported from Alive2: alive-tv/loops/nested-self-loop.srctgt.ll
// TEST-ARGS: --unroll=2
module {
  tt.func public @src(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %c = arith.cmpi slt, %n, %c1 : i32
    cf.cond_br %c, ^done(%c0 : i32), ^outer(%c0, %c0 : i32, i32)
  ^outer(%i: i32, %acc: i32):
    cf.br ^inner(%c0, %acc : i32, i32)
  ^inner(%j: i32, %a: i32):
    %a_next = arith.addi %a, %c1 : i32
    %j_next = arith.addi %j, %c1 : i32
    %jc = arith.cmpi slt, %j_next, %c3 : i32
    cf.cond_br %jc, ^inner(%j_next, %a_next : i32, i32), ^latch(%a_next : i32)
  ^latch(%acc_next: i32):
    %i_next = arith.addi %i, %c1 : i32
    %ic = arith.cmpi slt, %i_next, %n : i32
    cf.cond_br %ic, ^outer(%i_next, %acc_next : i32, i32), ^done(%acc_next : i32)
  ^done(%r: i32):
    tt.return %r : i32
  }
  tt.func public @tgt(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cm1 = arith.constant -1 : i32
    %c3 = arith.constant 3 : i32
    %c = arith.cmpi slt, %n, %c1 : i32
    cf.cond_br %c, ^done(%c0 : i32), ^outer(%c0, %c0 : i32, i32)
  ^outer(%i: i32, %acc: i32):
    cf.br ^inner(%c0, %acc : i32, i32)
  ^inner(%j: i32, %a: i32):
    %a_next = arith.subi %a, %cm1 : i32
    %j_next = arith.addi %j, %c1 : i32
    %jc = arith.cmpi slt, %j_next, %c3 : i32
    cf.cond_br %jc, ^inner(%j_next, %a_next : i32, i32), ^latch(%a_next : i32)
  ^latch(%acc_next: i32):
    %i_next = arith.addi %i, %c1 : i32
    %ic = arith.cmpi slt, %i_next, %n : i32
    cf.cond_br %ic, ^outer(%i_next, %acc_next : i32, i32), ^done(%acc_next : i32)
  ^done(%r: i32):
    tt.return %r : i32
  }
}
