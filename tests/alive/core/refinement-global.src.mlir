// Ported from Alive2: alive-tv/refinement/global.src.ll
// Four disjoint global slots modeled as offsets 0..3 from %base.
module {
  tt.func public @f(%base: !tt.ptr<i32>) {
    %o0 = arith.constant 0 : i32
    %o1 = arith.constant 1 : i32
    %o2 = arith.constant 2 : i32
    %o3 = arith.constant 3 : i32
    %x = tt.addptr %base, %o0 : !tt.ptr<i32>, i32
    %y = tt.addptr %base, %o1 : !tt.ptr<i32>, i32
    %z = tt.addptr %base, %o2 : !tt.ptr<i32>, i32
    %w = tt.addptr %base, %o3 : !tt.ptr<i32>, i32
    %c10 = arith.constant 10 : i32
    %c20 = arith.constant 20 : i32
    %c30 = arith.constant 30 : i32
    %c40 = arith.constant 40 : i32
    tt.store %x, %c10 : !tt.ptr<i32>
    tt.store %y, %c20 : !tt.ptr<i32>
    tt.store %z, %c30 : !tt.ptr<i32>
    tt.store %w, %c40 : !tt.ptr<i32>
    tt.return
  }
}
