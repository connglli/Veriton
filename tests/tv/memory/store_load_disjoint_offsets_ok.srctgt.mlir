// Sound: store-to-load forwarding skips provably disjoint offset stores and folds concat(extract).
module {
  tt.func public @src(%p: !tt.ptr<i64>, %x: i64, %y: i64) -> i64 {
    %c1 = arith.constant 1 : i32
    %p1 = tt.addptr %p, %c1 : !tt.ptr<i64>, i32
    tt.store %p, %x : !tt.ptr<i64>
    tt.store %p1, %y : !tt.ptr<i64>
    %r = tt.load %p : !tt.ptr<i64>
    tt.return %r : i64
  }
  tt.func public @tgt(%p: !tt.ptr<i64>, %x: i64, %y: i64) -> i64 {
    %c1 = arith.constant 1 : i32
    %p1 = tt.addptr %p, %c1 : !tt.ptr<i64>, i32
    tt.store %p, %x : !tt.ptr<i64>
    tt.store %p1, %y : !tt.ptr<i64>
    %r = tt.load %p : !tt.ptr<i64>
    tt.return %x : i64
  }
}
