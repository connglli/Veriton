// Ported from Alive2: alive-tv/bugs/pr18223.srctgt.ll
// TEST-ARGS: --unroll=4
// ERROR: Value mismatch
module {
  tt.func public @src(%b: !tt.ptr<i32>, %c: !tt.ptr<i32>, %d: !tt.ptr<i32>, %f: !tt.ptr<i32>, %h: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cm1 = arith.constant -1 : i32
    %c5 = arith.constant 5 : i32
    %true = arith.constant true
    %false = arith.constant false
    tt.store %b, %c0 : !tt.ptr<i32>
    %v0 = tt.load %c : !tt.ptr<i32>
    %tobool = arith.cmpi eq, %v0, %c0 : i32
    cf.cond_br %tobool, ^for_body_us(%c0, %c0 : i32, i32), ^for_body(%c0, %c0 : i32, i32)
  ^for_body_us(%inc2_us: i32, %sm_us: i32):
    %sub_us = arith.addi %sm_us, %cm1 : i32
    %cmp1_us = arith.cmpi uge, %sub_us, %inc2_us : i32
    %conv_us = arith.extui %cmp1_us : i1 to i32
    cf.cond_br %true, ^for_inc_us, ^if_then_us
  ^if_then_us:
    cf.br ^for_inc_us
  ^for_inc_us:
    %inc_us = arith.addi %inc2_us, %c1 overflow<nsw> : i32
    %cmp_us = arith.cmpi slt, %inc_us, %c5 : i32
    cf.cond_br %cmp_us, ^for_body_us(%inc_us, %inc_us : i32, i32), ^for_end(%inc_us, %conv_us : i32, i32)
  ^for_body(%inc2: i32, %sm: i32):
    %sub = arith.addi %sm, %cm1 : i32
    %cmp1 = arith.cmpi uge, %sub, %inc2 : i32
    %conv = arith.extui %cmp1 : i1 to i32
    cf.cond_br %false, ^for_inc, ^if_then
  ^if_then:
    tt.store %h, %c0 : !tt.ptr<i32>
    cf.br ^for_inc
  ^for_inc:
    %inc = arith.addi %inc2, %c1 overflow<nsw> : i32
    %cmp = arith.cmpi slt, %inc, %c5 : i32
    cf.cond_br %cmp, ^for_body(%inc, %inc : i32, i32), ^for_end(%inc, %conv : i32, i32)
  ^for_end(%inc_lcssa: i32, %conv_lcssa: i32):
    tt.store %d, %c1 : !tt.ptr<i32>
    tt.store %b, %inc_lcssa : !tt.ptr<i32>
    tt.store %f, %conv_lcssa : !tt.ptr<i32>
    tt.return %conv_lcssa : i32
  }
  tt.func public @tgt(%b: !tt.ptr<i32>, %c: !tt.ptr<i32>, %d: !tt.ptr<i32>, %f: !tt.ptr<i32>, %h: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c5 = arith.constant 5 : i32
    %true = arith.constant true
    %false = arith.constant false
    tt.store %b, %c0 : !tt.ptr<i32>
    %v0 = tt.load %c : !tt.ptr<i32>
    %tobool = arith.cmpi eq, %v0, %c0 : i32
    cf.cond_br %tobool, ^for_body_us(%c0 : i32), ^for_body(%c0 : i32)
  ^for_body_us(%inc2_us: i32):
    cf.cond_br %true, ^for_inc_us, ^if_then_us
  ^if_then_us:
    cf.br ^for_inc_us
  ^for_inc_us:
    %inc_us = arith.addi %inc2_us, %c1 overflow<nsw> : i32
    %exit_us = arith.cmpi ne, %inc_us, %c5 : i32
    cf.cond_br %exit_us, ^for_body_us(%inc_us : i32), ^for_end(%c5, %c1 : i32, i32)
  ^for_body(%inc2: i32):
    cf.cond_br %false, ^for_inc, ^if_then
  ^if_then:
    tt.store %h, %c0 : !tt.ptr<i32>
    cf.br ^for_inc
  ^for_inc:
    %inc = arith.addi %inc2, %c1 overflow<nsw> : i32
    %exit = arith.cmpi ne, %inc, %c5 : i32
    cf.cond_br %exit, ^for_body(%inc : i32), ^for_end(%c5, %c1 : i32, i32)
  ^for_end(%inc_lcssa: i32, %conv_lcssa: i32):
    tt.store %d, %c1 : !tt.ptr<i32>
    tt.store %b, %inc_lcssa : !tt.ptr<i32>
    tt.store %f, %conv_lcssa : !tt.ptr<i32>
    tt.return %conv_lcssa : i32
  }
}
