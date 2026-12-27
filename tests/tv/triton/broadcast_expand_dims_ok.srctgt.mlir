// Sound: expand_dims + broadcast matches splat for scalar-origin tensor.
module {
  tt.func public @src(%x: i32) -> tensor<2x4xi32> {
    %s = tt.splat %x : i32 -> tensor<4xi32>
    %e = tt.expand_dims %s {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %b = tt.broadcast %e : tensor<1x4xi32> -> tensor<2x4xi32>
    tt.return %b : tensor<2x4xi32>
  }
  tt.func public @tgt(%x: i32) -> tensor<2x4xi32> {
    %s = tt.splat %x : i32 -> tensor<2x4xi32>
    tt.return %s : tensor<2x4xi32>
  }
}
