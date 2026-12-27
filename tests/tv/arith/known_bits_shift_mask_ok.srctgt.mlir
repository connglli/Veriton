// Sound: known-bits folding simplifies shift-by-const, redundant mask, and shift-amount bounds.
module {
  tt.func public @src(%x: i32, %y: i8) -> i32 {
    %c4 = arith.constant 4 : i32
    %c7 = arith.constant 7 : i32
    %sh = arith.andi %x, %c7 : i32
    %s1 = arith.shli %x, %c4 : i32
    %s2 = arith.shrui %s1, %c4 : i32
    %ext = arith.extui %y : i8 to i32
    %c255 = arith.constant 255 : i32
    %m = arith.andi %ext, %c255 : i32
    %r = arith.shli %m, %sh : i32
    %out = arith.addi %s2, %r : i32
    tt.return %out : i32
  }
  tt.func public @tgt(%x: i32, %y: i8) -> i32 {
    %c7 = arith.constant 7 : i32
    %sh = arith.andi %x, %c7 : i32
    %c268435455 = arith.constant 268435455 : i32
    %s2 = arith.andi %x, %c268435455 : i32
    %ext = arith.extui %y : i8 to i32
    %r = arith.shli %ext, %sh : i32
    %out = arith.addi %s2, %r : i32
    tt.return %out : i32
  }
}
