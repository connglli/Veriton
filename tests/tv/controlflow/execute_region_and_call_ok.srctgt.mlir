// Verify scf.execute_region (with multi-block CFG) and tt.call inlining parity.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --passes=inline --func=src %s | grep -q "Transformation seems to be correct!"
module {
  tt.func private @helper(%a: i32, %b: i32) -> i32 {
    %s = arith.addi %a, %b : i32
    tt.return %s : i32
  }

  tt.func @src(%x: i32, %y: i32, %c: i1) -> i32 {
    %h = tt.call @helper(%x, %y) : (i32, i32) -> i32
    %r = scf.execute_region -> i32 {
      cf.cond_br %c, ^bb1, ^bb2
    ^bb1:
      %t = arith.addi %h, %x : i32
      scf.yield %t : i32
    ^bb2:
      %f = arith.subi %h, %y : i32
      scf.yield %f : i32
    }
    tt.return %r : i32
  }

  tt.func @tgt(%x: i32, %y: i32, %c: i1) -> i32 {
    %s = arith.addi %x, %y : i32
    %t = arith.addi %s, %x : i32
    %r = arith.select %c, %t, %x : i32
    tt.return %r : i32
  }
}
