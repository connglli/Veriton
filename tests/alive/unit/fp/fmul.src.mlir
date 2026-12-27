// Ported from Alive2: unit/fp/fmul.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @mul_half(%a: f16) -> f16 {
    %c = arith.constant 0.5 : f16
    %t = arith.mulf %a, %c : f16
    tt.return %t : f16
  }

  tt.func @mul_quarter(%a: f16) -> f16 {
    %c = arith.constant 0.25 : f16
    %t = arith.mulf %a, %c : f16
    tt.return %t : f16
  }

  tt.func @mul_neg1(%a: f16) -> f16 {
    %c = arith.constant -1.0 : f16
    %t = arith.mulf %a, %c : f16
    tt.return %t : f16
  }

  tt.func @mul_assoc_exact(%a: f16) -> f16 {
    %c2 = arith.constant 2.0 : f16
    %c3 = arith.constant 3.125 : f16
    %t1 = arith.mulf %a, %c2 : f16
    %t = arith.mulf %t1, %c3 : f16
    tt.return %t : f16
  }
}
