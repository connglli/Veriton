// Ported from Alive2: unit/fp/fdiv.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @div2(%a: f16) -> f16 {
    %c = arith.constant 2.0 : f16
    %t = arith.divf %a, %c : f16
    tt.return %t : f16
  }

  tt.func @div4(%a: f16) -> f16 {
    %c = arith.constant 4.0 : f16
    %t = arith.divf %a, %c : f16
    tt.return %t : f16
  }

  tt.func @const_ninf_poison() -> f64 {
    %a = arith.constant 3.0 : f64
    %b = arith.constant 0.0 : f64
    %t = arith.divf %a, %b fastmath<ninf> : f64
    tt.return %t : f64
  }
}
