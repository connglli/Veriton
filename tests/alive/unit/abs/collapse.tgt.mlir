// Paired target for collapse.src.mlir
module {
  tt.func @t0(%a: i8) -> i8 {
    %r = math.absi %a : i8
    tt.return %r : i8
  }

  tt.func @t1(%a: i8) -> i8 {
    %r = math.absi %a : i8
    tt.return %r : i8
  }
}
