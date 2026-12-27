// Ported from Alive2: alive-tv/attrs/nocapture-icmp.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%p: !tt.ptr<i8>, %q: !tt.ptr<i8>) -> i1 {
    %ip = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %iq = tt.ptr_to_int %q : !tt.ptr<i8> -> i64
    %c = arith.cmpi eq, %ip, %iq : i64
    tt.return %c : i1
  }
  tt.func public @tgt(%p: !tt.ptr<i8>, %q: !tt.ptr<i8>) -> i1 {
    %f = arith.constant false
    tt.return %f : i1
  }
}
