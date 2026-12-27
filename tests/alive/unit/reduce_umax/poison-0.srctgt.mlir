// Ported from Alive2: unit/reduce_umax/poison-0.opt
// TEST-ARGS: --allow-poison-input
// ERROR: Target is more poisonous than source
module {
  tt.func @src(%x: tensor<2xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.maxui %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }
  tt.func @tgt(%x: tensor<2xi8>) -> i8 {
    %r = ub.poison : i8
    tt.return %r : i8
  }
}
