// Ported from Alive2: alive-tv/memory/storeptr.src.ll
// Disjoint %ptr and %pptr: storing 257 to %ptr and %ptr to %pptr, reloading %ptr2 from %pptr yields 257.
module {
  tt.func public @src(%pptr: !tt.ptr<i64>, %ptr: !tt.ptr<i64>) -> i64 {
    %ip = tt.ptr_to_int %ptr : !tt.ptr<i64> -> i64
    %ipp = tt.ptr_to_int %pptr : !tt.ptr<i64> -> i64
    %diff = arith.subi %ipp, %ip : i64
    %c8 = arith.constant 8 : i64
    %cm8 = arith.constant -8 : i64
    %d1 = arith.cmpi sge, %diff, %c8 : i64
    %d2 = arith.cmpi sle, %diff, %cm8 : i64
    %disj = arith.ori %d1, %d2 : i1
    llvm.intr.assume %disj : i1
    %v257 = arith.constant 257 : i64
    tt.store %ptr, %v257 : !tt.ptr<i64>
    tt.store %pptr, %ip : !tt.ptr<i64>
    %raw2 = tt.load %pptr : !tt.ptr<i64>
    %ptr2 = tt.int_to_ptr %raw2 : i64 -> !tt.ptr<i64>
    %i = tt.load %ptr2 : !tt.ptr<i64>
    tt.return %i : i64
  }
  tt.func public @tgt(%pptr: !tt.ptr<i64>, %ptr: !tt.ptr<i64>) -> i64 {
    %ip = tt.ptr_to_int %ptr : !tt.ptr<i64> -> i64
    %ipp = tt.ptr_to_int %pptr : !tt.ptr<i64> -> i64
    %diff = arith.subi %ipp, %ip : i64
    %c8 = arith.constant 8 : i64
    %cm8 = arith.constant -8 : i64
    %d1 = arith.cmpi sge, %diff, %c8 : i64
    %d2 = arith.cmpi sle, %diff, %cm8 : i64
    %disj = arith.ori %d1, %d2 : i1
    llvm.intr.assume %disj : i1
    %v257 = arith.constant 257 : i64
    tt.store %ptr, %v257 : !tt.ptr<i64>
    tt.store %pptr, %ip : !tt.ptr<i64>
    %raw2 = tt.load %pptr : !tt.ptr<i64>
    %ptr2 = tt.int_to_ptr %raw2 : i64 -> !tt.ptr<i64>
    %i = tt.load %ptr2 : !tt.ptr<i64>
    tt.return %v257 : i64
  }
}
