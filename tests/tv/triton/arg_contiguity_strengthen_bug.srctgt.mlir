// Unsound: strengthening tt.contiguity on @tgt introduces UB when lanes are non-contiguous.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%x: tensor<4xi32>) -> tensor<4xi32> {
    tt.return %x : tensor<4xi32>
  }
  tt.func public @tgt(%x: tensor<4xi32> {tt.contiguity = 4 : i32}) -> tensor<4xi32> {
    tt.return %x : tensor<4xi32>
  }
}
