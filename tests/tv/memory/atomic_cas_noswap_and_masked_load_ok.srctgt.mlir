// Sound: atomic_cas with mismatching cmp preserves memory, and masked atomic_load reads active lanes only.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c99 = arith.constant 99 : i32
    %true = arith.constant true
    tt.store %p, %c1 : !tt.ptr<i32>
    %old = tt.atomic_cas acq_rel, gpu, %p, %c2, %c99 : (!tt.ptr<i32>, i32, i32) -> i32
    %cur = tt.atomic_load relaxed, gpu, %p, %true : (!tt.ptr<i32>, i1) -> i32
    %sum = arith.addi %old, %cur : i32
    tt.return %sum : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    tt.store %p, %c1 : !tt.ptr<i32>
    tt.return %c2 : i32
  }
}
