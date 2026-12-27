// Cross-check bit-exact C fmod semantics between veriton-exec (Z3) and veriton-eval (APFloat).
// TEST-ARGS: --check-ub --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: unreachable
module {
  tt.func public @remf_pos() -> f64 {
    %a = arith.constant 5.0 : f64
    %b = arith.constant 3.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }
  tt.func public @remf_neg() -> f64 {
    %a = arith.constant -4.0 : f64
    %b = arith.constant 2.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }
}
