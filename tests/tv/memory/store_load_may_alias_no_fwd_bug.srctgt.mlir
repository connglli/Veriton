// Unsound: intervening may-alias store to unknown %q prevents forwarding earlier store to %p.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %x: i32, %y: i32) -> i32 {
    tt.store %p, %x : !tt.ptr<i32>
    tt.store %q, %y : !tt.ptr<i32>
    %r = tt.load %p : !tt.ptr<i32>
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %x: i32, %y: i32) -> i32 {
    tt.store %p, %x : !tt.ptr<i32>
    tt.store %q, %y : !tt.ptr<i32>
    tt.return %x : i32
  }
}
