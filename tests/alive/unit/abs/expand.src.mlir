// Ported from Alive2: unit/abs/expand.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @t0(%a: i8) -> i8 {
    %r = math.absi %a : i8
    tt.return %r : i8
  }
}
