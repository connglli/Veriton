// Ported from Alive2: alive-tv/loops/multi-exit-fail.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Value mismatch
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    cf.br ^for_cond(%c0, %c0 : i32, i32)
  ^for_cond(%i: i32, %r: i32):
    %is1 = arith.cmpi eq, %i, %c1 : i32
    cf.cond_br %is1, ^for_end, ^chk2
  ^chk2:
    %is2 = arith.cmpi eq, %i, %c2 : i32
    cf.cond_br %is2, ^for_end, ^chk3
  ^chk3:
    %is3 = arith.cmpi eq, %i, %c3 : i32
    cf.cond_br %is3, ^for_end, ^for_body
  ^for_body:
    %inc = arith.addi %r, %c2 : i32
    %inc1 = arith.addi %i, %c1 : i32
    cf.br ^for_cond(%inc1, %inc : i32, i32)
  ^for_end:
    tt.return %r : i32
  }
  tt.func public @tgt() -> i32 {
    %c4 = arith.constant 4 : i32
    tt.return %c4 : i32
  }
}
