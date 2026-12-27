// Ported from Alive2: unit/umax/poison-0.opt
// TEST-ARGS: --allow-poison-input
// ERROR: Target is more poisonous than source
module {
  tt.func @src(%a: i8, %b: i8) -> i8 {
    %r = arith.maxui %a, %b : i8
    tt.return %r : i8
  }
  tt.func @tgt(%a: i8, %b: i8) -> i8 {
    %r = ub.poison : i8
    tt.return %r : i8
  }
}
