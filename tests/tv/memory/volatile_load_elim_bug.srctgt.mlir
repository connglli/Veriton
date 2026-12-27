// Unsound: eliminating a dead volatile load violates volatile side-effect semantics.
// ERROR: Volatile memory access mismatch
// EXPECT-EVAL: CONFIRMED_VOLATILE
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %unused = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    tt.return %v : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    tt.return %v : i32
  }
}
