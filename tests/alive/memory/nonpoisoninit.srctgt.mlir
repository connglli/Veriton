// Ported from Alive2: alive-tv/memory/nonpoisoninit.srctgt.ll
// With --allow-poison-input=false (Veriton default, matching Alive2 -disable-poison-input),
// initial memory should also be non-poison so branching on a loaded byte is not UB.
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> i8 {
    %v = tt.load %p : !tt.ptr<i8>
    %z = arith.constant 0 : i8
    tt.return %z : i8
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> i8 {
    %v = tt.load %p : !tt.ptr<i8>
    %z = arith.constant 0 : i8
    %c = arith.cmpi eq, %v, %z : i8
    %r = scf.if %c -> (i8) {
      scf.yield %z : i8
    } else {
      scf.yield %z : i8
    }
    tt.return %r : i8
  }
}
