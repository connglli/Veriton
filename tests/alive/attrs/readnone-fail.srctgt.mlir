// Ported from Alive2: alive-tv/attrs/readnone-fail.srctgt.ll
// ERROR: Value mismatch
// Comparing %x == %y and dereferencing %y is valid; result may be non-zero.
module {
  tt.func public @src(%x: !tt.ptr<i8>, %y: !tt.ptr<i8>) -> i8 {
    %ix = tt.ptr_to_int %x : !tt.ptr<i8> -> i64
    %iy = tt.ptr_to_int %y : !tt.ptr<i8> -> i64
    %c = arith.cmpi eq, %ix, %iy : i64
    %r = scf.if %c -> (i8) {
      %v = tt.load %y : !tt.ptr<i8>
      scf.yield %v : i8
    } else {
      %z = arith.constant 0 : i8
      scf.yield %z : i8
    }
    tt.return %r : i8
  }
  tt.func public @tgt(%x: !tt.ptr<i8>, %y: !tt.ptr<i8>) -> i8 {
    %z = arith.constant 0 : i8
    tt.return %z : i8
  }
}
