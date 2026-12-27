// Ported from Alive2: alive-tv/memory/gep-vector2.srctgt.ll
module {
  tt.func public @src(%Global: !tt.ptr<i8>) {
    %pf16 = tt.bitcast %Global : !tt.ptr<i8> -> !tt.ptr<f16>
    %c1 = arith.constant 1 : i64
    %A16 = tt.addptr %pf16, %c1 : !tt.ptr<f16>, i64
    %A = tt.bitcast %A16 : !tt.ptr<f16> -> !tt.ptr<i8>
    %z = arith.constant 0 : i8
    tt.store %A, %z : !tt.ptr<i8>
    tt.return
  }
  tt.func public @tgt(%Global: !tt.ptr<i8>) {
    %c2 = arith.constant 2 : i64
    %A = tt.addptr %Global, %c2 : !tt.ptr<i8>, i64
    %z = arith.constant 0 : i8
    tt.store %A, %z : !tt.ptr<i8>
    tt.return
  }
}
