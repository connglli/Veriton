// Sound: atomic_cas on a known stored value swaps when cmp matches and returns old value.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %a: i32, %b: i32) -> i32 {
    tt.store %p, %a : !tt.ptr<i32>
    %old = tt.atomic_cas acq_rel, gpu, %p, %a, %b : (!tt.ptr<i32>, i32, i32) -> i32
    %cur = tt.atomic_load relaxed, gpu, %p : (!tt.ptr<i32>) -> i32
    %sum = arith.addi %old, %cur : i32
    tt.return %sum : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %a: i32, %b: i32) -> i32 {
    tt.store %p, %b : !tt.ptr<i32>
    %sum = arith.addi %a, %b : i32
    tt.return %sum : i32
  }
}
