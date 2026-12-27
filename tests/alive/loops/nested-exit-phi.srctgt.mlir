// Ported from Alive2: alive-tv/loops/nested-exit-phi.srctgt.ll
// TEST-ARGS: --unroll=2
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %false = arith.constant false
    cf.br ^bb1(%c0 : i32)
  ^bb1(%v2: i32):
    cf.br ^bb3
  ^bb3:
    %v4 = arith.muli %v2, %c1 : i32
    cf.br ^bb5
  ^bb5:
    cf.cond_br %false, ^bb3, ^bb6
  ^bb6:
    %v7 = arith.cmpi slt, %v2, %c1 : i32
    cf.cond_br %v7, ^bb1(%c1 : i32), ^bb8
  ^bb8:
    tt.return %v4 : i32
  }
  tt.func public @tgt() -> i32 {
    %c1 = arith.constant 1 : i32
    tt.return %c1 : i32
  }
}
