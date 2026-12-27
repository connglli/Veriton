// Ported from Alive2: unit/reduce_smin/single-lane.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @t0(%x: tensor<1xi8>) -> i8 {
    %r = tt.unsplat %x : tensor<1xi8>
    tt.return %r : i8
  }

  tt.func @t1(%x: tensor<1xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.minsi %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<1xi8>) -> i8
    tt.return %r : i8
  }
}
