// Sound: De Morgan's law ~(a & b) == (~a) | (~b).
module {
  tt.func public @src(%a: i32, %b: i32) -> i32 {
    %m = arith.constant -1 : i32
    %ab = arith.andi %a, %b : i32
    %r = arith.xori %ab, %m : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%a: i32, %b: i32) -> i32 {
    %m = arith.constant -1 : i32
    %na = arith.xori %a, %m : i32
    %nb = arith.xori %b, %m : i32
    %r = arith.ori %na, %nb : i32
    tt.return %r : i32
  }
}
