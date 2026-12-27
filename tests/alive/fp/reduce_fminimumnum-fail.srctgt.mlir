// Ported from Alive2: alive-tv/fp/reduce_fminimumnum-fail.srctgt.ll
// ERROR: Value mismatch
// Padded to power-of-2 tensor<4xf64> for Triton dialect validity.
module {
  tt.func public @src() -> f64 {
    %v = arith.constant dense<[0x7FF4000000000000, 0.000000e+00, 1.000000e+00, 1.000000e+00]> : tensor<4xf64>
    %r = "tt.reduce"(%v) <{axis = 0 : i32}> ({
    ^bb0(%a: f64, %b: f64):
      %m = arith.minnumf %a, %b : f64
      tt.reduce.return %m : f64
    }) : (tensor<4xf64>) -> f64
    tt.return %r : f64
  }
  tt.func public @tgt() -> f64 {
    %qnan = arith.constant 0x7FF8000000000000 : f64
    tt.return %qnan : f64
  }
}
