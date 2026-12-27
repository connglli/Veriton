// Sound: unsplat(splat(x)) == x.
module {
  tt.func public @src(%x: i32) -> i32 {
    %s = tt.splat %x : i32 -> tensor<1xi32>
    %u = tt.unsplat %s : tensor<1xi32>
    tt.return %u : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    tt.return %x : i32
  }
}
