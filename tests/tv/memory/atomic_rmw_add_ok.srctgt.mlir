// Sound: atomic_rmw add returns old value and stores old + delta.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %d: i32) -> i32 {
    %old = tt.atomic_rmw add, relaxed, gpu, %p, %d : (!tt.ptr<i32>, i32) -> i32
    tt.return %old : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %d: i32) -> i32 {
    %old = tt.load %p : !tt.ptr<i32>
    %nv = arith.addi %old, %d : i32
    tt.store %p, %nv : !tt.ptr<i32>
    tt.return %old : i32
  }
}
