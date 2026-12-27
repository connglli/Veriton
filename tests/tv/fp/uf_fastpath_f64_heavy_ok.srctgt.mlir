// Sound: heavy f64 div/fma/sqrt/mul equivalence verified instantaneously via UF-to-IEEE fast path.
module {
  tt.func public @src(%a: f64, %b: f64, %c: f64) -> f64 {
    %s = arith.addf %a, %b : f64
    %m = arith.mulf %s, %c : f64
    %f = math.fma %m, %a, %b : f64
    %q = math.sqrt %f : f64
    %d = arith.divf %q, %c : f64
    tt.return %d : f64
  }
  tt.func public @tgt(%a: f64, %b: f64, %c: f64) -> f64 {
    %s = arith.addf %b, %a : f64
    %m = arith.mulf %c, %s : f64
    %f = math.fma %a, %m, %b : f64
    %q = math.sqrt %f : f64
    %d = arith.divf %q, %c : f64
    tt.return %d : f64
  }
}
