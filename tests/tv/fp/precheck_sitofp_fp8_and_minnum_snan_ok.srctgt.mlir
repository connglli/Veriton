// Verify evalIntToFP NaN canonicalization for f8E4M3FN and IEEE-754-2019
// minimumnum/maximumnum sNaN semantics agree between SMT and --concrete-precheck.
// RUN: %veriton-tv --concrete-precheck %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src() -> (i8, f32) {
    %m500i = arith.constant -500 : i32
    %f8 = arith.sitofp %m500i : i32 to f8E4M3FN
    %b8 = arith.bitcast %f8 : f8E4M3FN to i8
    %snan_i = arith.constant 2139095041 : i32
    %snan = arith.bitcast %snan_i : i32 to f32
    %one = arith.constant 1.0 : f32
    %mn = arith.minnumf %snan, %one : f32
    tt.return %b8, %mn : i8, f32
  }
  tt.func @tgt() -> (i8, f32) {
    %m500f = arith.constant -500.0 : f32
    %f8 = arith.truncf %m500f : f32 to f8E4M3FN
    %b8 = arith.bitcast %f8 : f8E4M3FN to i8
    %one = arith.constant 1.0 : f32
    tt.return %b8, %one : i8, f32
  }
}
