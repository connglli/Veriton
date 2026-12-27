// Ported from Alive2: unit/fp/fma.opt & fma-poison.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @zero() -> f32 {
    %z = arith.constant 0.0 : f32
    %t = math.fma %z, %z, %z : f32
    tt.return %t : f32
  }

  tt.func @const_fold() -> f32 {
    %c1 = arith.constant 1.0 : f32
    %c2 = arith.constant 2.0 : f32
    %c3 = arith.constant 3.0 : f32
    %t = math.fma %c1, %c2, %c3 : f32
    tt.return %t : f32
  }

  tt.func @add_mul_exact() -> f16 {
    %c5 = arith.constant 5.0 : f16
    %c4 = arith.constant 4.0 : f16
    %c2 = arith.constant 2.0 : f16
    %m = arith.mulf %c5, %c4 : f16
    %t = arith.addf %c2, %m : f16
    tt.return %t : f16
  }

  tt.func @poison_c(%a: f32, %b: f32) -> f32 {
    %p = ub.poison : f32
    %t = math.fma %a, %b, %p : f32
    tt.return %t : f32
  }

  tt.func @poison_ab(%c: f32) -> f32 {
    %p = ub.poison : f32
    %t = math.fma %p, %p, %c : f32
    tt.return %t : f32
  }
}
