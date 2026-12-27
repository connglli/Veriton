// Ported from Alive2: unit/fabs/fabs.opt & absneg.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @absneg(%x: f32) -> f32 {
    %a = arith.negf %x : f32
    %b = math.absf %a : f32
    tt.return %b : f32
  }

  tt.func @const1() -> f32 {
    %c = arith.constant -1.0 : f32
    %r = math.absf %c : f32
    tt.return %r : f32
  }

  tt.func @const2() -> f64 {
    %c = arith.constant 2.0 : f64
    %r = math.absf %c : f64
    tt.return %r : f64
  }

  tt.func @fabs_twice(%x: f32) -> f32 {
    %k = math.absf %x : f32
    %r = math.absf %k : f32
    tt.return %r : f32
  }
}
