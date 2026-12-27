// Ported from Alive2: alive-tv/bugs/pr23757.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%cell_ptr: !tt.ptr<i32>) -> i1 {
    %c1 = arith.constant 1 : i32
    %imax = arith.constant 2147483647 : i32
    %imin = arith.constant -2147483648 : i32
    %v1 = tt.load %cell_ptr : !tt.ptr<i32>
    %v2 = arith.cmpi eq, %v1, %imax : i32
    %v3 = arith.addi %v1, %c1 overflow<nsw> : i32
    %inc0 = arith.select %v2, %imin, %v3 : i32
    tt.store %cell_ptr, %inc0 : !tt.ptr<i32>
    %v4 = arith.cmpi sgt, %inc0, %v1 : i32
    tt.return %v4 : i1
  }
  tt.func public @tgt(%cell_ptr: !tt.ptr<i32>) -> i1 {
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %v1 = tt.load %cell_ptr : !tt.ptr<i32>
    %v2 = arith.addi %v1, %c1 overflow<nsw> : i32
    tt.store %cell_ptr, %v2 : !tt.ptr<i32>
    tt.return %true : i1
  }
}
