// Ported from Alive2: alive-tv/memory/punning-ptrint.srctgt.ll
module {
  tt.func public @f1(%pptr: !tt.ptr<i64>, %ptr: !tt.ptr<i8>) -> i64 {
    %addr = tt.ptr_to_int %ptr : !tt.ptr<i8> -> i64
    tt.store %pptr, %addr : !tt.ptr<i64>
    tt.return %addr : i64
  }
  tt.func public @f2(%pptr: !tt.ptr<i64>, %ptr: !tt.ptr<i8>) -> i16 {
    %addr = tt.ptr_to_int %ptr : !tt.ptr<i8> -> i64
    tt.store %pptr, %addr : !tt.ptr<i64>
    %r = arith.trunci %addr : i64 to i16
    tt.return %r : i16
  }
  tt.func public @f3(%pptr: !tt.ptr<i64>, %glb: !tt.ptr<i8> {tt.divisibility = 256 : i32}) -> i8 {
    %addr = tt.ptr_to_int %glb : !tt.ptr<i8> -> i64
    tt.store %pptr, %addr : !tt.ptr<i64>
    %z = arith.constant 0 : i8
    tt.return %z : i8
  }
}
