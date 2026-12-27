// Ported from Alive2: alive-tv/fp/reduce_fminimumnum.srctgt.ll
// NaN element is ignored by minnumf reduction. Padded to tensor<4xf64> for Triton.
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
    %c0 = arith.constant 0.000000e+00 : f64
    tt.return %c0 : f64
  }
}
