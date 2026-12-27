// Paired target for fma.src.mlir
module {
  tt.func @zero() -> f32 {
    %t = arith.constant 0.0 : f32
    tt.return %t : f32
  }

  tt.func @const_fold() -> f32 {
    %t = arith.constant 5.0 : f32
    tt.return %t : f32
  }

  tt.func @add_mul_exact() -> f16 {
    %c5 = arith.constant 5.0 : f16
    %c4 = arith.constant 4.0 : f16
    %c2 = arith.constant 2.0 : f16
    %t = math.fma %c5, %c4, %c2 : f16
    tt.return %t : f16
  }

  tt.func @poison_c(%a: f32, %b: f32) -> f32 {
    %t = ub.poison : f32
    tt.return %t : f32
  }

  tt.func @poison_ab(%c: f32) -> f32 {
    %t = ub.poison : f32
    tt.return %t : f32
  }
}
