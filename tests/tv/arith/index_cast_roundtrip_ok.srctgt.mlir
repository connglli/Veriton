// Sound: index_cast i32 -> index -> i32 is identity.
module {
  tt.func public @src(%x: i32) -> i32 {
    %ix = arith.index_cast %x : i32 to index
    %y = arith.index_cast %ix : index to i32
    tt.return %y : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    tt.return %x : i32
  }
}
