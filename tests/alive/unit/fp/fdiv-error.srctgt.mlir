// Ported from Alive2: unit/fp/fdiv-error.opt
// ERROR: Value mismatch
module {
  tt.func @src(%a: f16) -> f16 {
    %c2 = arith.constant 2.0 : f16
    %c8 = arith.constant 8.0 : f16
    %t1 = arith.divf %a, %c2 : f16
    %t = arith.mulf %t1, %c8 : f16
    tt.return %t : f16
  }
  tt.func @tgt(%a: f16) -> f16 {
    %c4 = arith.constant 4.0 : f16
    %t = arith.mulf %a, %c4 : f16
    tt.return %t : f16
  }
}
