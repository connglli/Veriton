// Ported from Alive2: alive-tv/loops/multi-exit-complex-ssa-fail.srctgt.ll
// TEST-ARGS: --unroll=4
// ERROR: Value mismatch
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c4 = arith.constant 4 : i32
    %c8 = arith.constant 8 : i32
    cf.br ^for_cond(%c0, %c0 : i32, i32)
  ^for_cond(%i: i32, %r: i32):
    %cmp = arith.cmpi uge, %i, %c4 : i32
    cf.cond_br %cmp, ^for_end2, ^for_body
  ^for_body:
    %inc = arith.addi %r, %c2 : i32
    %inc1 = arith.addi %i, %c1 : i32
    %cmp2 = arith.cmpi eq, %inc, %c8 : i32
    cf.cond_br %cmp2, ^for_end1, ^for_cond(%inc1, %inc : i32, i32)
  ^for_end1:
    cf.br ^pre_exit
  ^for_end2:
    cf.br ^pre_exit
  ^pre_exit:
    cf.br ^exit
  ^exit:
    tt.return %r : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 0 : i32
    tt.return %c : i32
  }
}
