// Ported from Alive2: unit/abs/expand-poison-1.opt
// ERROR: Target is more poisonous than source
module {
  tt.func @src(%a: i8) -> i8 {
    %r = math.absi %a : i8
    tt.return %r : i8
  }
  tt.func @tgt(%a: i8) -> i8 {
    %c0 = arith.constant 0 : i8
    %is_neg = arith.cmpi slt, %a, %c0 : i8
    %neg = arith.subi %c0, %a overflow<nsw> : i8
    %r = arith.select %is_neg, %neg, %a : i8
    tt.return %r : i8
  }
}
