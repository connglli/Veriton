// Ported from Alive2: alive-tv/memory/glb-fail-1.src.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%x: !tt.ptr<i32>) -> i32 {
    %v = tt.load %x : !tt.ptr<i32>
    %c5 = arith.constant 5 : i32
    %eq = arith.cmpi eq, %v, %c5 : i32
    llvm.intr.assume %eq : i1
    tt.return %v : i32
  }
  tt.func public @tgt(%x: !tt.ptr<i32>) -> i32 {
    %c1 = arith.constant 1 : i32
    tt.return %c1 : i32
  }
}
