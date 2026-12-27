// Ported from Alive2: alive-tv/abs.v2.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%v: i8) -> i8 {
    %c0 = arith.constant 0 : i8
    %neg_v = arith.subi %c0, %v overflow<nsw> : i8
    %cmp = arith.cmpi slt, %v, %c0 : i8
    %r = arith.select %cmp, %neg_v, %v : i8
    tt.return %r : i8
  }
  tt.func public @tgt(%v0: i8) -> i8 {
    %r = math.absi %v0 : i8
    tt.return %r : i8
  }
}
