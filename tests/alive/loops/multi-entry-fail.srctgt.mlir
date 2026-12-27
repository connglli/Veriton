// Ported from Alive2: alive-tv/loops/multi-entry-fail.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Value mismatch
module {
  tt.func public @src(%a: !tt.ptr<i8>, %cond_bits: i32) -> !tt.ptr<i8> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    cf.br ^while1(%a, %cond_bits : !tt.ptr<i8>, i32)
  ^while1(%p0: !tt.ptr<i8>, %bits: i32):
    %p0_next = tt.addptr %p0, %c1 : !tt.ptr<i8>, i32
    %cmp = arith.trunci %bits : i32 to i1
    %bits_next = arith.shrui %bits, %c1 : i32
    cf.cond_br %cmp, ^while2(%c0, %p0 : i32, !tt.ptr<i8>), ^while1(%p0_next, %bits_next : !tt.ptr<i8>, i32)
  ^while2(%i: i32, %p1: !tt.ptr<i8>):
    %i_next = arith.addi %i, %c1 : i32
    %p1_next = tt.addptr %p1, %c1 : !tt.ptr<i8>, i32
    %cmp3 = arith.cmpi eq, %c2, %i : i32
    cf.cond_br %cmp3, ^ret(%p1 : !tt.ptr<i8>), ^while2_latch
  ^while2_latch:
    cf.br ^while2(%i_next, %p1_next : i32, !tt.ptr<i8>)
  ^ret(%res: !tt.ptr<i8>):
    tt.return %res : !tt.ptr<i8>
  }
  tt.func public @tgt(%a: !tt.ptr<i8>, %cond_bits: i32) -> !tt.ptr<i8> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    cf.br ^while1(%a, %cond_bits : !tt.ptr<i8>, i32)
  ^while1(%p0: !tt.ptr<i8>, %bits: i32):
    %p0_next = tt.addptr %p0, %c1 : !tt.ptr<i8>, i32
    %cmp = arith.trunci %bits : i32 to i1
    %bits_next = arith.shrui %bits, %c1 : i32
    cf.cond_br %cmp, ^while2(%c0 : i32), ^while1(%p0_next, %bits_next : !tt.ptr<i8>, i32)
  ^while2(%i: i32):
    %p1 = tt.addptr %p0, %i : !tt.ptr<i8>, i32
    %i_next = arith.addi %i, %c1 : i32
    %cmp3 = arith.cmpi eq, %c2, %i : i32
    cf.cond_br %cmp3, ^ret(%p0 : !tt.ptr<i8>), ^while2_latch
  ^while2_latch:
    cf.br ^while2(%i_next : i32)
  ^ret(%res: !tt.ptr<i8>):
    tt.return %res : !tt.ptr<i8>
  }
}
