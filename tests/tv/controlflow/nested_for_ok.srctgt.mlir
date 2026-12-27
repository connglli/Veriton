// Sound: 2x3 nested loop incrementing accumulator by 1 equals init + 6.
module {
  tt.func public @src(%init: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%a = %init) -> (i32) : i32 {
      %r2 = scf.for %j = %c0 to %c3 step %c1 iter_args(%b = %a) -> (i32) : i32 {
        %n = arith.addi %b, %c1 : i32
        scf.yield %n : i32
      }
      scf.yield %r2 : i32
    }
    tt.return %r : i32
  }
  tt.func public @tgt(%init: i32) -> i32 {
    %c6 = arith.constant 6 : i32
    %r = arith.addi %init, %c6 : i32
    tt.return %r : i32
  }
}
