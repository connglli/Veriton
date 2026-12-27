// Paired target for fabs.src.mlir
module {
  tt.func @absneg(%x: f32) -> f32 {
    %b = math.absf %x : f32
    tt.return %b : f32
  }

  tt.func @const1() -> f32 {
    %r = arith.constant 1.0 : f32
    tt.return %r : f32
  }

  tt.func @const2() -> f64 {
    %r = arith.constant 2.0 : f64
    tt.return %r : f64
  }

  tt.func @fabs_twice(%x: f32) -> f32 {
    %r = math.absf %x : f32
    tt.return %r : f32
  }
}
