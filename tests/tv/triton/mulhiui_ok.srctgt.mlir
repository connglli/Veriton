// Sound: tt.mulhiui(x, y) on i16 equals upper 16 bits of 32-bit unsigned product.
module {
  tt.func public @src(%a: i16, %b: i16) -> i16 {
    %r = tt.mulhiui %a, %b : i16
    tt.return %r : i16
  }
  tt.func public @tgt(%a: i16, %b: i16) -> i16 {
    %c16 = arith.constant 16 : i32
    %ea = arith.extui %a : i16 to i32
    %eb = arith.extui %b : i16 to i32
    %p = arith.muli %ea, %eb : i32
    %s = arith.shrui %p, %c16 : i32
    %r = arith.trunci %s : i32 to i16
    tt.return %r : i16
  }
}
