// Ported from Alive2: unit/shl.opt (adapted to i64)
// TEST-ARGS: --allow-poison-input
module {
  tt.func @src(%a: i64, %b: i1) -> i64 {
    %s = arith.extsi %b : i1 to i64
    %r = arith.shli %a, %s : i64
    tt.return %r : i64
  }
  tt.func @tgt(%a: i64, %b: i1) -> i64 {
    %z = arith.extui %b : i1 to i64
    %r = arith.shli %a, %z : i64
    tt.return %r : i64
  }
}
