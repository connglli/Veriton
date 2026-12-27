// Ported from Alive2: unit/fp/fneg.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @id_f16(%a: f16) -> f16 {
    %t = arith.negf %a : f16
    tt.return %t : f16
  }

  tt.func @id_vec(%a: tensor<2xf32>) -> tensor<2xf32> {
    %t = arith.negf %a : tensor<2xf32>
    tt.return %t : tensor<2xf32>
  }

  tt.func @fsub_neg0(%a: f16) -> f16 {
    %nz = arith.constant -0.0 : f16
    %t = arith.subf %nz, %a : f16
    tt.return %t : f16
  }

  tt.func @neg_add_one(%a: f16) -> f16 {
    %c1 = arith.constant 1.0 : f16
    %t1 = arith.negf %a : f16
    %t = arith.addf %t1, %c1 : f16
    tt.return %t : f16
  }
}
