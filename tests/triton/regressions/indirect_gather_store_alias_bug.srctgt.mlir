// Upstream Triton regression: python/test/unit/language/test_core.py (test_indirect_store)
// Reordering two indirect stores that may alias corrupts global memory when indices collide.
// ERROR: Mismatch in global memory
module {
  tt.func public @src(%base: !tt.ptr<i32>, %i0: i32, %i1: i32) {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %p0 = tt.addptr %base, %i0 : !tt.ptr<i32>, i32
    %p1 = tt.addptr %base, %i1 : !tt.ptr<i32>, i32
    tt.store %p0, %c1 : !tt.ptr<i32>
    tt.store %p1, %c2 : !tt.ptr<i32>
    tt.return
  }

  tt.func public @tgt(%base: !tt.ptr<i32>, %i0: i32, %i1: i32) {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %p0 = tt.addptr %base, %i0 : !tt.ptr<i32>, i32
    %p1 = tt.addptr %base, %i1 : !tt.ptr<i32>, i32
    tt.store %p1, %c2 : !tt.ptr<i32>
    tt.store %p0, %c1 : !tt.ptr<i32>
    tt.return
  }
}
