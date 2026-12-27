// Sound: exercises known-bits folding across extui/extsi/ori/xori/addi/muli/shli/shrsi/cmpi.
module {
  tt.func public @src(%x: i8, %y: i32) -> (i1, i1, i1, i32) {
    %e = arith.extui %x : i8 to i32
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c4 = arith.constant 4 : i32
    %c8 = arith.constant 8 : i32
    // Known-bits bvsge (zext >=s 0) and bvult (zext <u 256)
    %ge0 = arith.cmpi sge, %e, %c0 : i32
    %lt256 = arith.cmpi ult, %e, %c256 : i32
    // Disjoint known-bits equality: ((x*4) | 1) != (y*4)
    %m1 = arith.muli %e, %c4 : i32
    %odd = arith.ori %m1, %c1 : i32
    %m2 = arith.muli %y, %c4 : i32
    %neq = arith.cmpi ne, %odd, %m2 : i32
    // Constant-amount shrsi on known-non-negative value matches shrui
    %s1 = arith.shrsi %e, %c2 : i32
    %c255 = arith.constant 255 : i32
    %mask = arith.andi %s1, %c255 : i32
    %low = arith.shli %e, %c8 : i32
    %sum = arith.addi %low, %mask : i32
    tt.return %ge0, %lt256, %neq, %sum : i1, i1, i1, i32
  }
  tt.func public @tgt(%x: i8, %y: i32) -> (i1, i1, i1, i32) {
    %true = arith.constant true
    %e = arith.extui %x : i8 to i32
    %c2 = arith.constant 2 : i32
    %c8 = arith.constant 8 : i32
    %s1 = arith.shrui %e, %c2 : i32
    %low = arith.shli %e, %c8 : i32
    %sum = arith.addi %low, %s1 : i32
    tt.return %true, %true, %true, %sum : i1, i1, i1, i32
  }
}
