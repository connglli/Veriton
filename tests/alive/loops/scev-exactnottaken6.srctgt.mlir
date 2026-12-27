// Ported from Alive2: alive-tv/loops/scev-exactnottaken6.srctgt.ll
// TEST-ARGS: --unroll=3 --allow-poison-input
// ERROR: Source is more defined than target
module {
  tt.func public @src(%n: i32, %m: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    cf.br ^loop(%c0 : i32)
  ^loop(%i: i32):
    %i_next = arith.addi %i, %c1 : i32
    %cond_i = arith.cmpi uge, %i, %n : i32
    %cond_i2 = arith.cmpi uge, %i, %m : i32
    %cond_or = arith.select %cond_i, %true, %cond_i2 : i1
    cf.cond_br %cond_or, ^exit, ^loop(%i_next : i32)
  ^exit:
    tt.return
  }
  tt.func public @tgt(%n: i32, %m: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    cf.br ^loop(%c0 : i32)
  ^loop(%i: i32):
    %i_next = arith.addi %i, %c1 : i32
    %cond_i = arith.cmpi uge, %i, %n : i32
    %cond_i2 = arith.cmpi uge, %i, %m : i32
    %cond_or = arith.select %cond_i, %true, %cond_i2 : i1
    cf.cond_br %cond_or, ^exit, ^loop(%i_next : i32)
  ^exit:
    %n_m_min = arith.minui %n, %m : i32
    %exact = arith.cmpi eq, %i, %n_m_min : i32
    llvm.intr.assume %exact : i1
    tt.return
  }
}
