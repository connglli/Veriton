// Ported from Alive2: alive-tv/bugs/pr1290.srctgt.ll
module {
  tt.func public @f(%out1: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %o1 = arith.constant 1 : i64
    %o2 = arith.constant 2 : i64
    %o3 = arith.constant 3 : i64
    %o4 = arith.constant 4 : i64
    %o5 = arith.constant 5 : i64
    %o6 = arith.constant 6 : i64
    %o7 = arith.constant 7 : i64
    %o8 = arith.constant 8 : i64
    tt.store %out1, %c0 : !tt.ptr<i32>
    %p1 = tt.addptr %out1, %o1 : !tt.ptr<i32>, i64
    tt.store %p1, %c0 : !tt.ptr<i32>
    %p2 = tt.addptr %out1, %o2 : !tt.ptr<i32>, i64
    tt.store %p2, %c0 : !tt.ptr<i32>
    %p3 = tt.addptr %out1, %o3 : !tt.ptr<i32>, i64
    tt.store %p3, %c0 : !tt.ptr<i32>
    %p4 = tt.addptr %out1, %o4 : !tt.ptr<i32>, i64
    tt.store %p4, %c0 : !tt.ptr<i32>
    %p5 = tt.addptr %out1, %o5 : !tt.ptr<i32>, i64
    tt.store %p5, %c0 : !tt.ptr<i32>
    %p6 = tt.addptr %out1, %o6 : !tt.ptr<i32>, i64
    tt.store %p6, %c0 : !tt.ptr<i32>
    %p7 = tt.addptr %out1, %o7 : !tt.ptr<i32>, i64
    tt.store %p7, %c0 : !tt.ptr<i32>
    %p8 = tt.addptr %out1, %o8 : !tt.ptr<i32>, i64
    tt.store %p8, %c0 : !tt.ptr<i32>
    tt.return
  }
}
