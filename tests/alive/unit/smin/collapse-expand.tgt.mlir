// Paired target for collapse-expand.src.mlir
module {
  tt.func @collapse(%a: i8, %b: i8) -> i8 {
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }

  tt.func @expand(%a: i8, %b: i8) -> i8 {
    %c = arith.cmpi slt, %a, %b : i8
    %r = arith.select %c, %a, %b : i8
    tt.return %r : i8
  }
}
