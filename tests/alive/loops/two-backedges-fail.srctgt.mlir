// Ported from Alive2: alive-tv/loops/two-backedges-fail.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Value mismatch
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    cf.br ^head1(%c0 : i32)
  ^head1(%i0: i32):
    cf.br ^body_1(%i0 : i32)
  ^body_1(%i: i32):
    %i_next = arith.addi %i, %c1 : i32
    %cond = arith.cmpi sgt, %i_next, %c2 : i32
    cf.cond_br %cond, ^exit, ^body_2
  ^body_2:
    %cond2 = arith.cmpi sgt, %i_next, %c1 : i32
    cf.cond_br %cond2, ^body_1(%i_next : i32), ^head1(%i_next : i32)
  ^exit:
    tt.return %i : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 3 : i32
    tt.return %c : i32
  }
}
