// ConcretePrecheck must bail out conservatively on fastmath<reassoc> instead
// of reporting a false-positive Value mismatch, and veriton-tv returns exit 2 on UNKNOWN.
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "UNKNOWN:"'
module {
  tt.func @src(%a: f32, %b: f32, %c: f32) -> f32 {
    %ab = arith.addf %a, %b fastmath<reassoc> : f32
    %r = arith.addf %ab, %c fastmath<reassoc> : f32
    tt.return %r : f32
  }

  tt.func @tgt(%a: f32, %b: f32, %c: f32) -> f32 {
    %bc = arith.addf %b, %c fastmath<reassoc> : f32
    %r = arith.addf %a, %bc fastmath<reassoc> : f32
    tt.return %r : f32
  }
}
