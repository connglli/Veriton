// Ported from Alive2: unit/poison-error.opt
// TEST-ARGS: --allow-poison-input
// ERROR: Target is more poisonous than source
module {
  tt.func @src(%i: i2) -> i2 {
    %c1 = arith.constant 1 : i2
    %x = arith.shli %i, %c1 : i2
    tt.return %x : i2
  }
  tt.func @tgt(%i: i2) -> i2 {
    %c3 = arith.constant 3 : i2
    %x = arith.addi %i, %c3 overflow<nsw> : i2
    tt.return %x : i2
  }
}
