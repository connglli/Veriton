// Ported from Alive2: alive-tv/attrs/dereferenceable.srctgt.ll
// When %p is dereferenceable(4) (modeled by a 4-byte read precondition in src),
// speculating a 4-byte load out of a branch is sound.
module {
  tt.func public @src(%c: i1, %p: !tt.ptr<i32>) -> i32 {
    %_deref = tt.load %p : !tt.ptr<i32>
    %val = scf.if %c -> (i32) {
      %v1 = tt.load %p : !tt.ptr<i32>
      scf.yield %v1 : i32
    } else {
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    }
    tt.return %val : i32
  }
  tt.func public @tgt(%c: i1, %p: !tt.ptr<i32>) -> i32 {
    %v1 = tt.load %p : !tt.ptr<i32>
    %z = arith.constant 0 : i32
    %val = arith.select %c, %v1, %z : i32
    tt.return %val : i32
  }
}
