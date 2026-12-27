// Verify known-bits folding on signed comparisons (slt/sle/sgt), bvor, and
// power-of-two LHS bvmul eliminates redundant checks syntactically.
// RUN: %veriton-tv --smt-stats %s | grep -q "syntactic_fastpath=yes"
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src(%x: i16) -> (i1, i1, i32) {
    %zx = arith.extui %x : i16 to i32
    %c4 = arith.constant 4 : i32
    %m = arith.muli %c4, %zx : i32
    %c0 = arith.constant 0 : i32
    %neg = arith.cmpi slt, %m, %c0 : i32
    %c1000000 = arith.constant 1000000 : i32
    %lt = arith.cmpi sle, %m, %c1000000 : i32
    %c3 = arith.constant 3 : i32
    %o1 = arith.ori %m, %c3 : i32
    %c1 = arith.constant 1 : i32
    %o2 = arith.ori %o1, %c1 : i32
    tt.return %neg, %lt, %o2 : i1, i1, i32
  }

  tt.func @tgt(%x: i16) -> (i1, i1, i32) {
    %zx = arith.extui %x : i16 to i32
    %c4 = arith.constant 4 : i32
    %m = arith.muli %c4, %zx : i32
    %false = arith.constant false
    %true = arith.constant true
    %c3 = arith.constant 3 : i32
    %o1 = arith.ori %m, %c3 : i32
    tt.return %false, %true, %o1 : i1, i1, i32
  }
}
