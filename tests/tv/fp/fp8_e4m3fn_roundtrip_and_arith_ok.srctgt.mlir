// Verify for ALL 256 possible OCP FP8 E4M3FN values that upcasting to f16
// (or f32) and downcasting back with RTNE is the exact identity (including
// all subnormals, exp=15 finite normals 256..448, +/-0.0, and 0x7F/0xFF NaNs),
// and that f8E4M3FN addf is commutative and negf is an involution.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src(%x: f8E4M3FN, %y: f8E4M3FN) -> (f8E4M3FN, f8E4M3FN, f8E4M3FN) {
    %h = tt.fp_to_fp %x : f8E4M3FN -> f16
    %r0 = tt.fp_to_fp %h, rounding = rtne : f16 -> f8E4M3FN
    %f = arith.extf %y : f8E4M3FN to f32
    %r1 = arith.truncf %f : f32 to f8E4M3FN
    %sum = arith.addf %x, %y : f8E4M3FN
    %n1 = arith.negf %sum : f8E4M3FN
    %r2 = arith.negf %n1 : f8E4M3FN
    tt.return %r0, %r1, %r2 : f8E4M3FN, f8E4M3FN, f8E4M3FN
  }

  tt.func @tgt(%x: f8E4M3FN, %y: f8E4M3FN) -> (f8E4M3FN, f8E4M3FN, f8E4M3FN) {
    %sum = arith.addf %y, %x : f8E4M3FN
    tt.return %x, %y, %sum : f8E4M3FN, f8E4M3FN, f8E4M3FN
  }
}
