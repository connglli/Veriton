// Unsound: storing ub.poison in one branch of scf.if must invalidate memNpAllTrue and fail memory refinement.
// ERROR: Mismatch in global memory
// EXPECT-EVAL: CONFIRMED_MEM
module {
  tt.func public @src(%p: !tt.ptr<i32>, %c: i1, %v: i32) {
    tt.store %p, %v : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %c: i1, %v: i32) {
    scf.if %c {
      %bad = ub.poison : i32
      tt.store %p, %bad : !tt.ptr<i32>
    } else {
      tt.store %p, %v : !tt.ptr<i32>
    }
    tt.return
  }
}
