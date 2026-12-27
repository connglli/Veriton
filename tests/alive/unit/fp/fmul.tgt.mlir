// Paired target for fmul.src.mlir
module {
  tt.func @mul_half(%a: f16) -> f16 {
    %c = arith.constant 2.0 : f16
    %t = arith.divf %a, %c : f16
    tt.return %t : f16
  }

  tt.func @mul_quarter(%a: f16) -> f16 {
    %c = arith.constant 4.0 : f16
    %t = arith.divf %a, %c : f16
    tt.return %t : f16
  }

  tt.func @mul_neg1(%a: f16) -> f16 {
    %z = arith.constant -0.0 : f16
    %t = arith.subf %z, %a : f16
    tt.return %t : f16
  }

  tt.func @mul_assoc_exact(%a: f16) -> f16 {
    %c6 = arith.constant 6.25 : f16
    %t = arith.mulf %a, %c6 : f16
    tt.return %t : f16
  }
}
