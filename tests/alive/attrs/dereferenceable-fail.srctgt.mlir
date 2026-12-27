// Ported from Alive2: alive-tv/attrs/dereferenceable-fail.srctgt.ll
// ERROR: Source is more defined than target
// dereferenceable(3) (bytes 0..2 readable) does NOT permit speculating a 4-byte load.
module {
  tt.func public @src(%c: i1, %p: !tt.ptr<i8>) -> i32 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %_b0 = tt.load %p : !tt.ptr<i8>
    %p1 = tt.addptr %p, %c1 : !tt.ptr<i8>, i64
    %_b1 = tt.load %p1 : !tt.ptr<i8>
    %p2 = tt.addptr %p, %c2 : !tt.ptr<i8>, i64
    %_b2 = tt.load %p2 : !tt.ptr<i8>
    %val = scf.if %c -> (i32) {
      %p32 = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32>
      %v1 = tt.load %p32 : !tt.ptr<i32>
      scf.yield %v1 : i32
    } else {
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    }
    tt.return %val : i32
  }
  tt.func public @tgt(%c: i1, %p: !tt.ptr<i8>) -> i32 {
    %p32 = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32>
    %v1 = tt.load %p32 : !tt.ptr<i32>
    %z = arith.constant 0 : i32
    %val = arith.select %c, %v1, %z : i32
    tt.return %val : i32
  }
}
