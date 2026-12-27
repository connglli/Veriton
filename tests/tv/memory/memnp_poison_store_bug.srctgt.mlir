// Unsound: storing an nsw-overflowing value in @tgt can poison global memory where @src is defined.
// ERROR: Mismatch in global memory
// EXPECT-EVAL: CONFIRMED_MEM
module {
  tt.func public @src(%p: !tt.ptr<i32>, %x: i32) {
    %c1 = arith.constant 1 : i32
    %s = arith.addi %x, %c1 : i32
    tt.store %p, %s : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %x: i32) {
    %c1 = arith.constant 1 : i32
    %s = arith.addi %x, %c1 overflow<nsw> : i32
    tt.store %p, %s : !tt.ptr<i32>
    tt.return
  }
}
