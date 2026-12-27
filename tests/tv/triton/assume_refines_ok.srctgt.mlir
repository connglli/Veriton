// Sound: llvm.intr.assume(%c) in source allows folding %c to true in target.
module {
  tt.func public @src(%c: i1) -> i1 {
    llvm.intr.assume %c : i1
    tt.return %c : i1
  }
  tt.func public @tgt(%c: i1) -> i1 {
    %t = arith.constant true
    tt.return %t : i1
  }
}
