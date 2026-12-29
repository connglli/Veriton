// Upstream Triton regression: arith.muli overflow flag introduction (nsw)
// Attaching overflow<nsw> to a wrapping integer multiply introduces poison on overflow.
// ERROR: Target is more poisonous
module {
  tt.func public @src(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %r = arith.muli %a, %b : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @tgt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %r = arith.muli %a, %b overflow<nsw> : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
