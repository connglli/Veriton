// Ported from Alive2: alive-tv/memory/aggregate-padding.srctgt.ll
// Writing poison to padding bytes is refined by leaving 0 in memory and returning poison.
module {
  tt.func public @src(%glb: !tt.ptr<i8>) -> i8 {
    %z32 = arith.constant 0 : i32
    %p32 = tt.bitcast %glb : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p32, %z32 : !tt.ptr<i32>
    %b0 = tt.load %glb : !tt.ptr<i8>
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %pad = ub.poison : i8
    tt.store %glb, %b0 : !tt.ptr<i8>
    %p1 = tt.addptr %glb, %c1 : !tt.ptr<i8>, i64
    %p2 = tt.addptr %glb, %c2 : !tt.ptr<i8>, i64
    %p3 = tt.addptr %glb, %c3 : !tt.ptr<i8>, i64
    tt.store %p1, %pad : !tt.ptr<i8>
    tt.store %p2, %pad : !tt.ptr<i8>
    tt.store %p3, %pad : !tt.ptr<i8>
    %padding = tt.load %p1 : !tt.ptr<i8>
    tt.return %padding : i8
  }
  tt.func public @tgt(%glb: !tt.ptr<i8>) -> i8 {
    %z32 = arith.constant 0 : i32
    %p32 = tt.bitcast %glb : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p32, %z32 : !tt.ptr<i32>
    %pad = ub.poison : i8
    tt.return %pad : i8
  }
}
