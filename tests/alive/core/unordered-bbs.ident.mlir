// Ported from Alive2: alive-tv/unordered-bbs.ident.ll
// TEST-ARGS: --unroll=4
module {
  tt.func public @g(%n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    cf.br ^AA(%n : i32)
  ^BB(%k: i32):
    %cond2 = arith.cmpi sgt, %k, %c0 : i32
    cf.cond_br %cond2, ^AA(%k : i32), ^EXIT
  ^AA(%cur: i32):
    %next = arith.subi %cur, %c1 : i32
    %cond = arith.cmpi sgt, %next, %c0 : i32
    cf.cond_br %cond, ^BB(%next : i32), ^EXIT
  ^EXIT:
    tt.return
  }
}
