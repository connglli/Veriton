// Ported from Alive2: alive-tv/loops/multi-exit5-fail.srctgt.ll
// TEST-ARGS: --unroll=3
// ERROR: Value mismatch
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c4 = arith.constant 4 : i32
    %c6 = arith.constant 6 : i32
    %c9 = arith.constant 9 : i32
    cf.br ^for_cond(%c0, %c0 : i32, i32)
  ^for_cond(%i: i32, %r: i32):
    %cmp = arith.cmpi uge, %i, %c4 : i32
    cf.cond_br %cmp, ^for_end2, ^for_body
  ^for_body:
    %inc = arith.addi %r, %c2 : i32
    %inc1 = arith.addi %i, %c1 : i32
    %cmp2 = arith.cmpi eq, %inc, %c6 : i32
    cf.cond_br %cmp2, ^for_end1, ^for_body2
  ^for_body2:
    %inc3 = arith.addi %inc, %c1 : i32
    %cmp3 = arith.cmpi eq, %inc3, %c9 : i32
    cf.cond_br %cmp3, ^for_end3, ^for_cond(%inc1, %inc3 : i32, i32)
  ^for_end1:
    cf.br ^exit(%r : i32)
  ^for_end2:
    cf.br ^exit(%r : i32)
  ^for_end3:
    cf.br ^exit(%inc3 : i32)
  ^exit(%p: i32):
    tt.return %p : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 6 : i32
    tt.return %c : i32
  }
}
