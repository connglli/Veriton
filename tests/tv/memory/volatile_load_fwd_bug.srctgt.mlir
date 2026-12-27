// Unsound: forwarding a prior store into a volatile load is invalid because volatile reads an external value.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    tt.store %p, %v : !tt.ptr<i32>
    %r = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    tt.store %p, %v : !tt.ptr<i32>
    tt.return %v : i32
  }
}
