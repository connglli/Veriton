// Regression test: tt.atomic_rmw xchg overwrites poison memory with a defined value.
// TEST-ARGS: --allow-poison-input
module {
  tt.func @src(%p: !tt.ptr<i32>) -> i32 {
    %pois = ub.poison : i32
    tt.store %p, %pois : !tt.ptr<i32>
    %c7 = arith.constant 7 : i32
    %old = tt.atomic_rmw exch, relaxed, gpu, %p, %c7 : (!tt.ptr<i32>, i32) -> i32
    %v = tt.load %p : !tt.ptr<i32>
    tt.return %v : i32
  }
  tt.func @tgt(%p: !tt.ptr<i32>) -> i32 {
    %c7 = arith.constant 7 : i32
    tt.store %p, %c7 : !tt.ptr<i32>
    tt.return %c7 : i32
  }
}
