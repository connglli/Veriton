// Ported from Alive2: alive-tv/loops/scev-exactnottaken3.srctgt.ll
// TEST-ARGS: --unroll=3 --allow-poison-input
module {
  tt.func public @src(%m: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %false = arith.constant false
    cf.br ^loop(%c0 : i32)
  ^loop(%i: i32):
    %i_next = arith.addi %i, %c1 : i32
    %cond_i = arith.cmpi ult, %i, %c2 : i32
    %cond_i2 = arith.cmpi ult, %i, %m : i32
    %cond = arith.select %cond_i, %cond_i2, %false : i1
    cf.cond_br %cond, ^loop(%i_next : i32), ^exit
  ^exit:
    tt.return
  }
  tt.func public @tgt(%m: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %false = arith.constant false
    cf.br ^loop(%c0 : i32)
  ^loop(%i: i32):
    %i_next = arith.addi %i, %c1 : i32
    %cond_i = arith.cmpi ult, %i, %c2 : i32
    %cond_i2 = arith.cmpi ult, %i, %m : i32
    %cond = arith.select %cond_i, %cond_i2, %false : i1
    cf.cond_br %cond, ^loop(%i_next : i32), ^exit
  ^exit:
    %n_m_min = arith.minui %c2, %m : i32
    %exact = arith.cmpi eq, %i, %n_m_min : i32
    llvm.intr.assume %exact : i1
    tt.return
  }
}
