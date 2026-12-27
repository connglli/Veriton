// Paired target for fdiv.src.mlir
module {
  tt.func @div2(%a: f16) -> f16 {
    %c = arith.constant 0.5 : f16
    %t = arith.mulf %a, %c : f16
    tt.return %t : f16
  }

  tt.func @div4(%a: f16) -> f16 {
    %c = arith.constant 0.25 : f16
    %t = arith.mulf %a, %c : f16
    tt.return %t : f16
  }

  tt.func @const_ninf_poison() -> f64 {
    %t = ub.poison : f64
    tt.return %t : f64
  }
}
