// Cross-check math.fma explicit rounding modes, single-rounded f32 sqrt, and ninf fast-math flags.
// RUN: bash -c 'out=$(%veriton-exec --check-poison %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Status: UB-free" && echo "$out" | grep -q "Return poison: reachable"'
// RUN: bash -c 'out=$(%veriton-exec --check-ub --check-poison --arg=0=0x3f800001 --arg=1=0x3f800001 --arg=2=0x00000001 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -qF "ret_0 = (fp #b0 #x7f #b00000000000000000000010)" && echo "$out" | grep -qF "ret_1 = (fp #b0 #x7f #b00000000000000000000011)" && echo "$out" | grep -qF "ret_2 = (fp #b0 #x7f #b00000000000000000000010)" && echo "$out" | grep -qF "ret_3 = (fp #b0 #x7f #b00000000000000000000000)" && echo "$out" | grep -qF "ret_4 = (fp #b0 #x7f #b00000000000000000000000)"'
// RUN: bash -c 'out=$(%veriton-eval --eval --arg=0=0x3f800001 --arg=1=0x3f800001 --arg=2=0x00000001 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "0x3f800002" && echo "$out" | grep -q "0x3f800003" && echo "$out" | grep -q "ret_3 = 1 (0x3f800000)" && echo "$out" | grep -q "Return poison: no"'
// RUN: bash -c 'out=$(%veriton-exec --check-poison --arg=0=0x7f800000 --arg=1=0x3f800000 --arg=2=0x00000000 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Return poison: reachable" && echo "$out" | grep -qF "ret_4 = poison"'
// RUN: bash -c 'out=$(%veriton-eval --eval --arg=0=0x7f800000 --arg=1=0x3f800000 --arg=2=0x00000000 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -qF "ret_4 = poison" && echo "$out" | grep -q "Return poison: yes"'
// RUN: bash -c 'out=$(%veriton-exec --check-ub --check-poison --arg=0=0x40000001 --arg=1=0xbf800000 --arg=2=0x3f800000 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -qF "ret_0 = (fp #b1 #x7f #b00000000000000000000010)" && echo "$out" | grep -qF "ret_3 = (fp #b0 #x7f #b01101010000010011110100)" && echo "$out" | grep -qF "ret_4 = (fp #b0 #x80 #b00000000000000000000000)"'
// RUN: bash -c 'out=$(%veriton-eval --eval --arg=0=0x40000001 --arg=1=0xbf800000 --arg=2=0x3f800000 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "0xbf800002" && echo "$out" | grep -q "0x3fb504f4" && echo "$out" | grep -q "0x40000000" && echo "$out" | grep -q "Return poison: no"'
module {
  tt.func public @f(%a: f32, %b: f32, %c: f32) -> (f32, f32, f32, f32, f32) {
    %f_dn = math.fma %a, %b, %c downward : f32
    %f_up = math.fma %a, %b, %c upward : f32
    %f_tz = math.fma %a, %b, %c toward_zero : f32
    %sq = math.sqrt %a : f32
    %fl = math.floor %a fastmath<ninf> : f32
    tt.return %f_dn, %f_up, %f_tz, %sq, %fl : f32, f32, f32, f32, f32
  }
}
