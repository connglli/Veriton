// Ported from Alive2: alive-tv/memory/aggregate-abi-alignment.srctgt.ll
// Storing 4 zero bytes at %p+0 does not clobber the byte stored at %p+4.
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> i8 {
    %c4 = arith.constant 4 : i64
    %v42 = arith.constant 42 : i8
    %z32 = arith.constant 0 : i32
    %q = tt.addptr %p, %c4 : !tt.ptr<i8>, i64
    tt.store %q, %v42 : !tt.ptr<i8>
    %p32 = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p32, %z32 : !tt.ptr<i32>
    %r = tt.load %q : !tt.ptr<i8>
    tt.return %r : i8
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> i8 {
    %c4 = arith.constant 4 : i64
    %v42 = arith.constant 42 : i8
    %z32 = arith.constant 0 : i32
    %q = tt.addptr %p, %c4 : !tt.ptr<i8>, i64
    tt.store %q, %v42 : !tt.ptr<i8>
    %p32 = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p32, %z32 : !tt.ptr<i32>
    tt.return %v42 : i8
  }
}
