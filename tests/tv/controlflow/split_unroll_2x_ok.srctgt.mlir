// Sound: 2x loop unrolling verified with split --src-unroll=4 --tgt-unroll=2.
// TEST-ARGS: --src-unroll=4 --tgt-unroll=2
module {
  tt.func public @src(%n: i32, %init: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %bound = arith.muli %n, %c2 : i32
    %r = scf.for %i = %c0 to %bound step %c1 iter_args(%acc = %init) -> (i32) : i32 {
      %next = arith.addi %acc, %i : i32
      scf.yield %next : i32
    }
    tt.return %r : i32
  }
  tt.func public @tgt(%n: i32, %init: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %bound = arith.muli %n, %c2 : i32
    %r = scf.for %i = %c0 to %bound step %c2 iter_args(%acc = %init) -> (i32) : i32 {
      %a1 = arith.addi %acc, %i : i32
      %i1 = arith.addi %i, %c1 : i32
      %a2 = arith.addi %a1, %i1 : i32
      scf.yield %a2 : i32
    }
    tt.return %r : i32
  }
}
