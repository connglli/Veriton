// Ported from Alive2: alive-tv/bugs/pr39510.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%a: i32) -> i1 {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %cmp = arith.cmpi slt, %a, %c0 : i32
    %sub = arith.subi %c0, %a overflow<nsw> : i32
    %cond = arith.select %cmp, %sub, %a : i32
    %r = arith.cmpi ne, %cond, %c2 : i32
    tt.return %r : i1
  }
  tt.func public @tgt(%a: i32) -> i1 {
    %true = arith.constant true
    tt.return %true : i1
  }
}
