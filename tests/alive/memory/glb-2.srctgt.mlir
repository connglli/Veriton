// Ported from Alive2: alive-tv/memory/glb-2.src.ll
// Little-endian byte extraction from two disjoint i32 stores (257 and 258 -> 1 + 2 = 3).
module {
  tt.func public @src(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>) -> i8 {
    %ix = tt.ptr_to_int %x : !tt.ptr<i32> -> i64
    %iy = tt.ptr_to_int %y : !tt.ptr<i32> -> i64
    %diff = arith.subi %iy, %ix : i64
    %c4 = arith.constant 4 : i64
    %cm4 = arith.constant -4 : i64
    %disj1 = arith.cmpi sge, %diff, %c4 : i64
    %disj2 = arith.cmpi sle, %diff, %cm4 : i64
    %disj = arith.ori %disj1, %disj2 : i1
    llvm.intr.assume %disj : i1
    %v257 = arith.constant 257 : i32
    %v258 = arith.constant 258 : i32
    tt.store %x, %v257 : !tt.ptr<i32>
    tt.store %y, %v258 : !tt.ptr<i32>
    %x8 = tt.bitcast %x : !tt.ptr<i32> -> !tt.ptr<i8>
    %y8 = tt.bitcast %y : !tt.ptr<i32> -> !tt.ptr<i8>
    %v = tt.load %x8 : !tt.ptr<i8>
    %w = tt.load %y8 : !tt.ptr<i8>
    %z = arith.addi %v, %w : i8
    tt.return %z : i8
  }
  tt.func public @tgt(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>) -> i8 {
    %ix = tt.ptr_to_int %x : !tt.ptr<i32> -> i64
    %iy = tt.ptr_to_int %y : !tt.ptr<i32> -> i64
    %diff = arith.subi %iy, %ix : i64
    %c4 = arith.constant 4 : i64
    %cm4 = arith.constant -4 : i64
    %disj1 = arith.cmpi sge, %diff, %c4 : i64
    %disj2 = arith.cmpi sle, %diff, %cm4 : i64
    %disj = arith.ori %disj1, %disj2 : i1
    llvm.intr.assume %disj : i1
    %v257 = arith.constant 257 : i32
    %v258 = arith.constant 258 : i32
    tt.store %x, %v257 : !tt.ptr<i32>
    tt.store %y, %v258 : !tt.ptr<i32>
    %c3 = arith.constant 3 : i8
    tt.return %c3 : i8
  }
}
