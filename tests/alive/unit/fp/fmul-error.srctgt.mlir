// Ported from Alive2: unit/fp/fmul-error.opt
// ERROR: Value mismatch
module {
  tt.func @src(%a: f16) -> f16 {
    %c3 = arith.constant 3.125 : f16
    %c2 = arith.constant 2.0 : f16
    %t1 = arith.mulf %a, %c3 : f16
    %t = arith.mulf %t1, %c2 : f16
    tt.return %t : f16
  }
  tt.func @tgt(%a: f16) -> f16 {
    %c6 = arith.constant 6.25 : f16
    %t = arith.mulf %a, %c6 : f16
    tt.return %t : f16
  }
}
