// Ported from Alive2: unit/copy.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @add_self(%x: i7, %y: i7) -> i7 {
    %a = arith.addi %x, %y : i7
    %r = arith.addi %a, %a : i7
    tt.return %r : i7
  }

  tt.func @recursive_copy(%x: i3, %y: i3) -> i3 {
    %c2 = arith.constant 2 : i3
    %a = arith.addi %x, %y : i3
    %b = arith.muli %a, %c2 : i3
    %c = arith.muli %b, %c2 : i3
    tt.return %c : i3
  }
}
