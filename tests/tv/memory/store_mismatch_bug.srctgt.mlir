// Storing a different byte to global memory is caught by the global memory check.
// ERROR: Mismatch in global memory
// EXPECT-EVAL: CONFIRMED_MEM
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) {
    tt.store %p, %v : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) {
    %c1 = arith.constant 1 : i32
    %w = arith.addi %v, %c1 : i32
    tt.store %p, %w : !tt.ptr<i32>
    tt.return
  }
}
