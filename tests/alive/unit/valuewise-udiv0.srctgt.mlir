// Ported from Alive2: unit/valuewise.opt
module {
  tt.func @src(%x: i8) -> i8 {
    %z = arith.constant 0 : i8
    %r = arith.divui %x, %z : i8
    tt.return %r : i8
  }
  tt.func @tgt(%x: i8) -> i8 {
    %r = arith.constant 42 : i8
    tt.return %r : i8
  }
}
