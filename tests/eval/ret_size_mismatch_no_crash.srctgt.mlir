// Verify veriton-eval handles return size mismatch safely without OOB read.
// RUN: not %veriton-eval --arg=0=1 %s | grep -q "CONFIRMED_VAL: ret\[0\] size mismatch"
module {
  tt.func @src(%x: i32) -> tensor<4xi32> {
    %r = tt.splat %x : i32 -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func @tgt(%x: i32) -> tensor<2xi32> {
    %r = tt.splat %x : i32 -> tensor<2xi32>
    tt.return %r : tensor<2xi32>
  }
}
