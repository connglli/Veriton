// Sound: f64 multiplication is commutative.
module {
  tt.func public @src(%a: f64, %b: f64) -> f64 {
    %r = arith.mulf %a, %b : f64
    tt.return %r : f64
  }
  tt.func public @tgt(%a: f64, %b: f64) -> f64 {
    %r = arith.mulf %b, %a : f64
    tt.return %r : f64
  }
}
