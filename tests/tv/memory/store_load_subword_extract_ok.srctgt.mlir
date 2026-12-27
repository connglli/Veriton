// Sound: storing i64 and reloading low and high i32 halves folds extract(concat) and bvadd offsets.
module {
  tt.func public @src(%p: !tt.ptr<i64>, %x: i64) -> (i32, i32) {
    tt.store %p, %x : !tt.ptr<i64>
    %p32 = tt.bitcast %p : !tt.ptr<i64> -> !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %p32_hi = tt.addptr %p32, %c1 : !tt.ptr<i32>, i32
    %lo = tt.load %p32 : !tt.ptr<i32>
    %hi = tt.load %p32_hi : !tt.ptr<i32>
    tt.return %lo, %hi : i32, i32
  }
  tt.func public @tgt(%p: !tt.ptr<i64>, %x: i64) -> (i32, i32) {
    tt.store %p, %x : !tt.ptr<i64>
    %c32 = arith.constant 32 : i64
    %lo = arith.trunci %x : i64 to i32
    %shr = arith.shrui %x, %c32 : i64
    %hi = arith.trunci %shr : i64 to i32
    tt.return %lo, %hi : i32, i32
  }
}
