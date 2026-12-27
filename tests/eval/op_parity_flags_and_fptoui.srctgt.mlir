// Regression test: veriton-eval parity with veriton-tv on trunci nsw, extui nneg,
// fptoui RTZ range, and fabs fastmath<nnan>.
// RUN: %veriton-eval %s | grep -q "DISAGREE_EQUAL"
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src() -> i16 {
    %f = arith.constant -0.25 : f16
    %u = arith.fptoui %f : f16 to i16
    %c5 = arith.constant 5 : i8
    %e = arith.extui %c5 nneg : i8 to i16
    %t = arith.trunci %e overflow<nsw> : i16 to i8
    %e2 = arith.extsi %t : i8 to i16
    %r = arith.addi %u, %e2 : i16
    tt.return %r : i16
  }
  tt.func @tgt() -> i16 {
    %c5 = arith.constant 5 : i16
    tt.return %c5 : i16
  }
}
