// Ported from Alive2: alive-tv/abs.v3.srctgt.ll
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
    %cmin = arith.constant -128 : i8
    %is_min = arith.cmpi eq, %v0, %cmin : i8
    %p = ub.poison : i8
    %abs = math.absi %v0 : i8
    %r = arith.select %is_min, %p, %abs : i8
    tt.return %r : i8
  }
}
