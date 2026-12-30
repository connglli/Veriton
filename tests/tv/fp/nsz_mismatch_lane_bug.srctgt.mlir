// Verify mismatch_lane uses semantic elemValRefines rather than raw string diff:
// lane 0 differs only in +0.0 vs -0.0 under fastmath<nsz> (valid refinement),
// while lane 1 genuinely mismatches (1.0 vs 2.0), so mismatch_lane must report ret_0[1].
// RUN: bash -c 'set +e; out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "mismatch_lane = ret_0\[1\]"'
module {
  tt.func @src() -> tensor<2xf32> {
    %a = arith.constant dense<[-0.0, 1.0]> : tensor<2xf32>
    %z = arith.constant dense<[-0.0, 0.0]> : tensor<2xf32>
    %r = arith.addf %a, %z fastmath<nsz> : tensor<2xf32>
    tt.return %r : tensor<2xf32>
  }

  tt.func @tgt() -> tensor<2xf32> {
    %r = arith.constant dense<[0.0, 2.0]> : tensor<2xf32>
    tt.return %r : tensor<2xf32>
  }
}
