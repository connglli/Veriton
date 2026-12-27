// Ported from Alive2: alive-tv/globals/const2.srctgt.ll
module {
  tt.func public @src(%glbl: !tt.ptr<i32>, %ptr: !tt.ptr<i32>) -> i32 {
    %gval = tt.load %glbl : !tt.ptr<i32>
    %c10 = arith.constant 10 : i32
    %is10 = arith.cmpi eq, %gval, %c10 : i32
    llvm.intr.assume %is10 : i1
    %A = tt.load %ptr : !tt.ptr<i32>
    %ip = tt.ptr_to_int %ptr : !tt.ptr<i32> -> i64
    %ig = tt.ptr_to_int %glbl : !tt.ptr<i32> -> i64
    %B = arith.cmpi eq, %ip, %ig : i64
    %C = arith.select %B, %A, %c10 : i32
    tt.return %C : i32
  }
  tt.func public @tgt(%glbl: !tt.ptr<i32>, %ptr: !tt.ptr<i32>) -> i32 {
    %c10 = arith.constant 10 : i32
    tt.return %c10 : i32
  }
}
