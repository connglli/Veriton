// Sound: ctpop(0)==0, ctlz(0)==8, cttz(0)==8 on i8.
module {
  tt.func public @src() -> (i8, i8, i8) {
    %z = arith.constant 0 : i8
    %p = math.ctpop %z : i8
    %l = math.ctlz %z : i8
    %t = math.cttz %z : i8
    tt.return %p, %l, %t : i8, i8, i8
  }
  tt.func public @tgt() -> (i8, i8, i8) {
    %c0 = arith.constant 0 : i8
    %c8 = arith.constant 8 : i8
    tt.return %c0, %c8, %c8 : i8, i8, i8
  }
}
