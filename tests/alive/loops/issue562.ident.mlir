// Ported from Alive2: alive-tv/loops/issue562.ident.ll
// TEST-ARGS: --unroll=1
module {
  tt.func public @f(%x: i32) -> i64 {
    %cm1_i32 = arith.constant -1 : i32
    %cm1_i64 = arith.constant -1 : i64
    %c0_i64 = arith.constant 0 : i64
    %c2_i64 = arith.constant 2 : i64
    %true = arith.constant true
    cf.br ^loop(%c2_i64 : i64)
  ^bb1:
    cf.br ^bb2(%cm1_i64 : i64)
  ^bb2(%ret: i64):
    tt.return %ret : i64
  ^loop(%j: i64):
    %cmp = arith.cmpi sgt, %x, %cm1_i32 : i32
    cf.cond_br %cmp, ^bb1, ^bbif
  ^bbif:
    cf.cond_br %true, ^bb2(%j : i64), ^loop(%c0_i64 : i64)
  }
}
