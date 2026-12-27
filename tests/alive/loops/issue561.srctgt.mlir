// Ported from Alive2: alive-tv/loops/issue561.srctgt.ll
// TEST-ARGS: --unroll=1
module {
  tt.func public @src(%t: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    cf.br ^loop(%c0_i64 : i64)
  ^loop(%iv: i64):
    %cmp38 = arith.cmpi sgt, %c2_i32, %t : i32
    cf.cond_br %cmp38, ^loop_exit(%c0_i64 : i64), ^ifmerge38
  ^ifmerge38:
    %cmp = arith.cmpi sgt, %c0_i32, %t : i32
    cf.cond_br %cmp, ^ifmerge, ^ifmerge46
  ^ifmerge46:
    %nextiv = arith.addi %iv, %c1_i64 : i64
    %condloop = arith.cmpi ult, %nextiv, %c2_i64 : i64
    cf.cond_br %condloop, ^loop(%nextiv : i64), ^for_end
  ^ifmerge:
    cf.br ^loop_exit(%iv : i64)
  ^loop_exit(%ph: i64):
    cf.br ^for_end
  ^for_end:
    tt.return %c0_i32 : i32
  }
  tt.func public @tgt(%t: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
