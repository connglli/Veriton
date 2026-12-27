// Ported from Alive2: unit/smax/collapse.opt & expand.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @collapse(%a: i8, %b: i8) -> i8 {
    %c = arith.cmpi sgt, %a, %b : i8
    %r = arith.select %c, %a, %b : i8
    tt.return %r : i8
  }

  tt.func @expand(%a: i8, %b: i8) -> i8 {
    %r = arith.maxsi %a, %b : i8
    tt.return %r : i8
  }
}
