// Ported from Alive2: alive-tv/memory/glb-reorder.src.ll
module {
  tt.func public @src(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>) -> i32 {
    %iA = tt.ptr_to_int %A : !tt.ptr<i32> -> i64
    %iB = tt.ptr_to_int %B : !tt.ptr<i32> -> i64
    %diff = arith.subi %iB, %iA : i64
    %c4 = arith.constant 4 : i64
    %cm4 = arith.constant -4 : i64
    %d1 = arith.cmpi sge, %diff, %c4 : i64
    %d2 = arith.cmpi sle, %diff, %cm4 : i64
    %disj = arith.ori %d1, %d2 : i1
    llvm.intr.assume %disj : i1
    %l = tt.load %A : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    tt.store %B, %c1 : !tt.ptr<i32>
    tt.return %l : i32
  }
  tt.func public @tgt(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>) -> i32 {
    %iA = tt.ptr_to_int %A : !tt.ptr<i32> -> i64
    %iB = tt.ptr_to_int %B : !tt.ptr<i32> -> i64
    %diff = arith.subi %iB, %iA : i64
    %c4 = arith.constant 4 : i64
    %cm4 = arith.constant -4 : i64
    %d1 = arith.cmpi sge, %diff, %c4 : i64
    %d2 = arith.cmpi sle, %diff, %cm4 : i64
    %disj = arith.ori %d1, %d2 : i1
    llvm.intr.assume %disj : i1
    %c1 = arith.constant 1 : i32
    tt.store %B, %c1 : !tt.ptr<i32>
    %l = tt.load %A : !tt.ptr<i32>
    tt.return %l : i32
  }
}
