// Ported from Alive2: alive-tv/memory/aggregate.tgt.ll
module {
  tt.func public @test1(%x: !tt.ptr<i8>) -> i32 {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %v0 = arith.constant -559038737 : i32
    %v1 = arith.constant 186 : i8
    %v2 = arith.constant -889275714 : i32
    %p0 = tt.bitcast %x : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p0, %v0 : !tt.ptr<i32>
    %p4 = tt.addptr %x, %c4 : !tt.ptr<i8>, i64
    tt.store %p4, %v1 : !tt.ptr<i8>
    %p8b = tt.addptr %x, %c8 : !tt.ptr<i8>, i64
    %p8 = tt.bitcast %p8b : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p8, %v2 : !tt.ptr<i32>
    tt.return %v0 : i32
  }
  tt.func public @test2(%x: !tt.ptr<i8>) -> i8 {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %v0 = arith.constant -559038737 : i32
    %v1 = arith.constant 186 : i8
    %v2 = arith.constant -889275714 : i32
    %p0 = tt.bitcast %x : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p0, %v0 : !tt.ptr<i32>
    %p4 = tt.addptr %x, %c4 : !tt.ptr<i8>, i64
    tt.store %p4, %v1 : !tt.ptr<i8>
    %p8b = tt.addptr %x, %c8 : !tt.ptr<i8>, i64
    %p8 = tt.bitcast %p8b : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p8, %v2 : !tt.ptr<i32>
    tt.return %v1 : i8
  }
  tt.func public @test3(%x: !tt.ptr<i8>) -> i32 {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %v0 = arith.constant -559038737 : i32
    %v1 = arith.constant 186 : i8
    %v2 = arith.constant -889275714 : i32
    %p0 = tt.bitcast %x : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p0, %v0 : !tt.ptr<i32>
    %p4 = tt.addptr %x, %c4 : !tt.ptr<i8>, i64
    tt.store %p4, %v1 : !tt.ptr<i8>
    %p8b = tt.addptr %x, %c8 : !tt.ptr<i8>, i64
    %p8 = tt.bitcast %p8b : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p8, %v2 : !tt.ptr<i32>
    tt.return %v2 : i32
  }
  tt.func public @test4(%x: !tt.ptr<i8>) -> i16 {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %v0 = arith.constant -559038737 : i32
    %v1 = arith.constant 186 : i8
    %v2 = arith.constant -889275714 : i32
    %p0 = tt.bitcast %x : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p0, %v0 : !tt.ptr<i32>
    %p4 = tt.addptr %x, %c4 : !tt.ptr<i8>, i64
    tt.store %p4, %v1 : !tt.ptr<i8>
    %p8b = tt.addptr %x, %c8 : !tt.ptr<i8>, i64
    %p8 = tt.bitcast %p8b : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p8, %v2 : !tt.ptr<i32>
    %ret = arith.constant 186 : i16
    tt.return %ret : i16
  }
}
