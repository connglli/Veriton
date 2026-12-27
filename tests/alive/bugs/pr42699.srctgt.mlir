// Ported from Alive2: alive-tv/bugs/pr42699.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%foo: !tt.ptr<i32>, %i: i64, %j: i64) -> i64 {
    %gep1 = tt.addptr %foo, %i : !tt.ptr<i32>, i64
    %foo8 = tt.bitcast %foo : !tt.ptr<i32> -> !tt.ptr<i8>
    %gep2 = tt.addptr %foo8, %j : !tt.ptr<i8>, i64
    %cast1 = tt.ptr_to_int %gep1 : !tt.ptr<i32> -> i64
    %cast2 = tt.ptr_to_int %gep2 : !tt.ptr<i8> -> i64
    %sub = arith.subi %cast1, %cast2 : i64
    tt.return %sub : i64
  }
  tt.func public @tgt(%foo: !tt.ptr<i32>, %i: i64, %j: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %idx = arith.shli %i, %c2 overflow<nuw> : i64
    %x = arith.subi %idx, %j : i64
    tt.return %x : i64
  }
}
