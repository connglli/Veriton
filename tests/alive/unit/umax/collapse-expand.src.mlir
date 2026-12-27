// Ported from Alive2: unit/umax/collapse.opt & expand.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @collapse(%a: i8, %b: i8) -> i8 {
    %c = arith.cmpi ugt, %a, %b : i8
    %r = arith.select %c, %a, %b : i8
    tt.return %r : i8
  }

  tt.func @expand(%a: i8, %b: i8) -> i8 {
    %r = arith.maxui %a, %b : i8
    tt.return %r : i8
  }
}
