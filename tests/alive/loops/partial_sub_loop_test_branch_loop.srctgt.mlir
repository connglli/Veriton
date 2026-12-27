// Ported from Alive2: alive-tv/loops/partial_sub_loop_test_branch_loop.srctgt.ll
// TEST-ARGS: --unroll=2
module {
  tt.func public @src(%end: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    cf.br ^outer_header(%c0 : i32)
  ^outer_header(%j: i32):
    cf.br ^preheader
  ^preheader:
    cf.br ^header(%c0 : i32)
  ^header(%i: i32):
    cf.br ^backedge
  ^backedge:
    %i_inc = arith.addi %i, %c1 : i32
    %cmp = arith.cmpi slt, %i_inc, %end : i32
    cf.cond_br %cmp, ^header(%i_inc : i32), ^outer_backedge
  ^outer_backedge:
    %j_inc = arith.addi %j, %c1 : i32
    %cmp_j = arith.cmpi slt, %j_inc, %end : i32
    cf.cond_br %cmp_j, ^outer_header(%j_inc : i32), ^exit
  ^exit:
    tt.return %i_inc : i32
  }
  tt.func public @tgt(%end: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    cf.br ^outer_header(%c0 : i32)
  ^outer_header(%j: i32):
    cf.br ^preheader
  ^preheader:
    cf.br ^header(%c0 : i32)
  ^header(%i: i32):
    cf.br ^backedge
  ^backedge:
    %i_inc = arith.addi %i, %c1 : i32
    %cmp = arith.cmpi slt, %i_inc, %end : i32
    cf.cond_br %cmp, ^header(%i_inc : i32), ^outer_backedge(%i_inc : i32)
  ^outer_backedge(%i_inc_lcssa: i32):
    %j_inc = arith.addi %j, %c1 : i32
    %cmp_j = arith.cmpi slt, %j_inc, %end : i32
    cf.cond_br %cmp_j, ^outer_header(%j_inc : i32), ^exit(%i_inc_lcssa : i32)
  ^exit(%res: i32):
    tt.return %res : i32
  }
}
