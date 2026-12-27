// Ported from Alive2: alive-tv/constexpr/string.src.ll
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> (i8, i8, i8, i8, i8, i8) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %c5 = arith.constant 5 : i32
    %ch = arith.constant 104 : i8
    %ce = arith.constant 101 : i8
    %cl = arith.constant 108 : i8
    %co = arith.constant 111 : i8
    %cz = arith.constant 0 : i8
    %p1 = tt.addptr %p, %c1 : !tt.ptr<i8>, i32
    %p2 = tt.addptr %p, %c2 : !tt.ptr<i8>, i32
    %p3 = tt.addptr %p, %c3 : !tt.ptr<i8>, i32
    %p4 = tt.addptr %p, %c4 : !tt.ptr<i8>, i32
    %p5 = tt.addptr %p, %c5 : !tt.ptr<i8>, i32
    tt.store %p, %ch : !tt.ptr<i8>
    tt.store %p1, %ce : !tt.ptr<i8>
    tt.store %p2, %cl : !tt.ptr<i8>
    tt.store %p3, %cl : !tt.ptr<i8>
    tt.store %p4, %co : !tt.ptr<i8>
    tt.store %p5, %cz : !tt.ptr<i8>
    %r0 = tt.load %p : !tt.ptr<i8>
    %r1 = tt.load %p1 : !tt.ptr<i8>
    %r2 = tt.load %p2 : !tt.ptr<i8>
    %r3 = tt.load %p3 : !tt.ptr<i8>
    %r4 = tt.load %p4 : !tt.ptr<i8>
    %r5 = tt.load %p5 : !tt.ptr<i8>
    tt.return %r0, %r1, %r2, %r3, %r4, %r5 : i8, i8, i8, i8, i8, i8
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> (i8, i8, i8, i8, i8, i8) {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %c5 = arith.constant 5 : i32
    %ch = arith.constant 104 : i8
    %ce = arith.constant 101 : i8
    %cl = arith.constant 108 : i8
    %co = arith.constant 111 : i8
    %cz = arith.constant 0 : i8
    %p1 = tt.addptr %p, %c1 : !tt.ptr<i8>, i32
    %p2 = tt.addptr %p, %c2 : !tt.ptr<i8>, i32
    %p3 = tt.addptr %p, %c3 : !tt.ptr<i8>, i32
    %p4 = tt.addptr %p, %c4 : !tt.ptr<i8>, i32
    %p5 = tt.addptr %p, %c5 : !tt.ptr<i8>, i32
    tt.store %p, %ch : !tt.ptr<i8>
    tt.store %p1, %ce : !tt.ptr<i8>
    tt.store %p2, %cl : !tt.ptr<i8>
    tt.store %p3, %cl : !tt.ptr<i8>
    tt.store %p4, %co : !tt.ptr<i8>
    tt.store %p5, %cz : !tt.ptr<i8>
    tt.return %ch, %ce, %cl, %cl, %co, %cz : i8, i8, i8, i8, i8, i8
  }
}
