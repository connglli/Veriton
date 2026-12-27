// Ported from Alive2: alive-tv/bugs/pr44306.srctgt.ll
// ERROR: Mismatch in global memory
module {
  tt.func public @src(%pz: !tt.ptr<i32>, %px: !tt.ptr<i32>, %py: !tt.ptr<i32>) {
    %t2 = tt.load %py : !tt.ptr<i32>
    %t3 = tt.load %px : !tt.ptr<i32>
    %cmp = arith.cmpi slt, %t2, %t3 : i32
    %sel = arith.select %cmp, %px, %py : !tt.ptr<i32>
    %sel64 = tt.bitcast %sel : !tt.ptr<i32> -> !tt.ptr<i64>
    %pz64 = tt.bitcast %pz : !tt.ptr<i32> -> !tt.ptr<i64>
    %r = tt.load %sel64 : !tt.ptr<i64>
    tt.store %pz64, %r : !tt.ptr<i64>
    tt.return
  }
  tt.func public @tgt(%pz: !tt.ptr<i32>, %px: !tt.ptr<i32>, %py: !tt.ptr<i32>) {
    %t2 = tt.load %py : !tt.ptr<i32>
    %t3 = tt.load %px : !tt.ptr<i32>
    %cmp = arith.cmpi slt, %t2, %t3 : i32
    %r1 = arith.select %cmp, %t3, %t2 : i32
    tt.store %pz, %r1 : !tt.ptr<i32>
    tt.return
  }
}
