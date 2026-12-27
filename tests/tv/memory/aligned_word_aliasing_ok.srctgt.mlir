// Sound: aligned multi-pointer i32/i64 accesses use 4-byte slot granularity cleanly.
module {
  tt.func public @src(%p: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                      %q: !tt.ptr<i64> {tt.divisibility = 16 : i32},
                      %v: i32) -> i32 {
    %c2 = arith.constant 2 : i32
    %p2 = tt.addptr %p, %c2 : !tt.ptr<i32>, i32
    tt.store %p, %v : !tt.ptr<i32>
    %x = tt.load %q : !tt.ptr<i64>
    tt.store %q, %x : !tt.ptr<i64>
    %r = tt.load %p : !tt.ptr<i32>
    %r2 = tt.load %p2 : !tt.ptr<i32>
    %sum = arith.addi %r, %r2 : i32
    tt.return %sum : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                      %q: !tt.ptr<i64> {tt.divisibility = 16 : i32},
                      %v: i32) -> i32 {
    %c2 = arith.constant 2 : i32
    %p2 = tt.addptr %p, %c2 : !tt.ptr<i32>, i32
    tt.store %p, %v : !tt.ptr<i32>
    %x = tt.load %q : !tt.ptr<i64>
    tt.store %q, %x : !tt.ptr<i64>
    %r2 = tt.load %p2 : !tt.ptr<i32>
    %sum = arith.addi %v, %r2 : i32
    tt.return %sum : i32
  }
}
