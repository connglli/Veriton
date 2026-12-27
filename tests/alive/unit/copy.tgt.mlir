// Paired target for copy.src.mlir
module {
  tt.func @add_self(%x: i7, %y: i7) -> i7 {
    %c1 = arith.constant 1 : i7
    %a = arith.addi %x, %y : i7
    %r = arith.shli %a, %c1 : i7
    tt.return %r : i7
  }

  tt.func @recursive_copy(%x: i3, %y: i3) -> i3 {
    %c2 = arith.constant 2 : i3
    %c1 = arith.constant 1 : i3
    %a = arith.addi %x, %y : i3
    %b = arith.muli %a, %c2 : i3
    %c = arith.shli %b, %c1 : i3
    tt.return %c : i3
  }
}
