// Ported from Alive2: unit/fp/fadd.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @fsub_zero_f64(%a: f64) -> f64 {
    %z = arith.constant 0.0 : f64
    %t = arith.subf %a, %z : f64
    tt.return %t : f64
  }

  tt.func @fsub_zero_f32(%a: f32) -> f32 {
    %z = arith.constant 0.0 : f32
    %t = arith.subf %a, %z : f32
    tt.return %t : f32
  }

  tt.func @fadd_id_f64(%a: f64) -> f64 {
    %z = arith.constant 0.0 : f64
    %t = arith.addf %a, %z : f64
    tt.return %t : f64
  }

  tt.func @fadd_id_f32(%a: f32) -> f32 {
    %z = arith.constant 0.0 : f32
    %t = arith.addf %a, %z : f32
    tt.return %t : f32
  }

  tt.func @fadd_id_f16(%a: f16, %b: f16) -> f16 {
    %t = arith.addf %a, %b : f16
    tt.return %t : f16
  }
}
