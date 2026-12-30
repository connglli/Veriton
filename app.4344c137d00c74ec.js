function N(t){let e=[],r="",i=!1,l=null;for(let s=0;s<t.length;s++){let o=t[s];if(l==="'"){if(o==="'")l=null;else r+=o;continue}if(l==='"'){if(o==='"')l=null;else if(o==="\\"&&s+1<t.length){let c=t[s+1];if(c==='"'||c==="\\"||c==="$"||c==="`")r+=c,s++;else r+=o}else r+=o;continue}if(/\s/.test(o)){if(i)e.push(r),r="",i=!1;continue}if(i=!0,o==="'"||o==='"')l=o;else if(o==="\\"&&s+1<t.length)r+=t[++s];else r+=o}if(l!==null)return{tokens:[],error:`Unterminated ${l} quote in arguments.`};if(i)e.push(r);return{tokens:e}}var p=[{id:"tv-add-comm",label:"TV: Tensor add commutativity (Verified)",tool:"veriton-tv",args:"",src:`module {
  tt.func @src(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %r = arith.addi %x, %y : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func @tgt(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %r = arith.addi %y, %x : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
`},{id:"tv-shift-bug",label:"TV: Signed vs unsigned shift (Refuted)",tool:"veriton-tv",args:"",src:`module {
  tt.func @src(%x: i32, %s: i32) -> i32 {
    %r = arith.shrsi %x, %s : i32
    tt.return %r : i32
  }

  tt.func @tgt(%x: i32, %s: i32) -> i32 {
    %r = arith.shrui %x, %s : i32
    tt.return %r : i32
  }
}
`},{id:"tv-nsw-poison",label:"TV: Unsound nsw flag addition (Refuted)",tool:"veriton-tv",args:"",src:`module {
  tt.func @src(%x: i32, %y: i32) -> i32 {
    %r = arith.addi %x, %y : i32
    tt.return %r : i32
  }

  tt.func @tgt(%x: i32, %y: i32) -> i32 {
    %r = arith.addi %x, %y overflow<nsw> : i32
    tt.return %r : i32
  }
}
`},{id:"tv-passes-combine",label:"TV: Verify --passes=triton-combine",tool:"veriton-tv",args:"--passes=triton-combine --smt-stats",src:`module {
  tt.func @addptr_combine(%p: !tt.ptr<f32>, %a: i32, %b: i32) -> !tt.ptr<f32> {
    %p1 = tt.addptr %p, %a : !tt.ptr<f32>, i32
    %p2 = tt.addptr %p1, %b : !tt.ptr<f32>, i32
    tt.return %p2 : !tt.ptr<f32>
  }
}
`},{id:"tv-axis-info",label:"TV: AxisInfo soundness (--check-axis-info)",tool:"veriton-tv",args:"--check-axis-info",src:`module {
  tt.func @aligned_range(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4x!tt.ptr<f32>> {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %splat = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptrs = tt.addptr %splat, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.return %ptrs : tensor<4x!tt.ptr<f32>>
  }
}
`},{id:"tv-fp8-roundtrip",label:"TV: Bit-exact OCP FP8 E4M3FN cast (Verified)",tool:"veriton-tv",args:"",src:`module {
  tt.func @src(%x: f8E4M3FN) -> f8E4M3FN {
    %w = arith.extf %x : f8E4M3FN to f16
    %n = arith.truncf %w : f16 to f8E4M3FN
    tt.return %n : f8E4M3FN
  }

  tt.func @tgt(%x: f8E4M3FN) -> f8E4M3FN {
    tt.return %x : f8E4M3FN
  }
}
`},{id:"exec-div-ub",label:"Exec: Find divsi UB witness (--check-ub)",tool:"veriton-exec",args:"--check-ub",src:`module {
  tt.func @signed_div(%a: i32, %b: i32) -> i32 {
    %q = arith.divsi %a, %b : i32
    tt.return %q : i32
  }
}
`},{id:"eval-concrete",label:"Eval: Concrete evaluation (--eval --arg=...)",tool:"veriton-eval",args:"--eval --arg=0=42 --arg=1=7",src:`module {
  tt.func @compute(%a: i32, %b: i32) -> i32 {
    %sum = arith.addi %a, %b : i32
    %prod = arith.muli %sum, %b : i32
    tt.return %prod : i32
  }
}
`}];var F={"&":"&amp;","<":"&lt;",">":"&gt;"};function w(t){return t.replace(/[&<>]/g,(e)=>F[e]??e)}var $=new Set(["module","attributes","loc","dense","sparse","true","false","to","step","iter_args","else","private","public","nested","fastmath","overflow","none","nsw","nuw","exact"]),P=/^(?:index|bf16|f16|f32|f64|f8E4M3FN|f8E5M2|f8E4M3FNUZ|f8E5M2FNUZ|i\d+|si\d+|ui\d+|tensor|memref|vector)$/,V=/(\/\/[^\n]*)|("(?:\\.|[^"\\])*")|(@[A-Za-z_$.-][A-Za-z0-9_$.-]*)|(%[A-Za-z0-9_$.#-]+)|(\^[A-Za-z0-9_$.-]+)|(![A-Za-z_][A-Za-z0-9_$.]*)|(\#[A-Za-z_][A-Za-z0-9_$.]*)|(\b[a-z][a-z0-9_]*\.[a-zA-Z0-9_.]+)|(\b0[xX][0-9a-fA-F]+\b|\b-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;function S(t){let e="",r=0;for(let i of t.matchAll(V)){let l=i.index??0;if(l>r)e+=w(t.slice(r,l));let s=i[0],o=w(s);if(i[1])e+=`<span class="tok-comment">${o}</span>`;else if(i[2])e+=`<span class="tok-string">${o}</span>`;else if(i[3])e+=`<span class="tok-symbol">${o}</span>`;else if(i[4])e+=`<span class="tok-ssa">${o}</span>`;else if(i[5])e+=`<span class="tok-block">${o}</span>`;else if(i[6])e+=`<span class="tok-type">${o}</span>`;else if(i[7])e+=`<span class="tok-attr">${o}</span>`;else if(i[8])e+=`<span class="tok-op">${o}</span>`;else if(i[9])e+=`<span class="tok-number">${o}</span>`;else if(i[10])if(P.test(s))e+=`<span class="tok-type">${o}</span>`;else if($.has(s))e+=`<span class="tok-kw">${o}</span>`;else e+=o;else e+=o;r=l+s.length}if(r<t.length)e+=w(t.slice(r));if(t.endsWith(`
`))e+=" ";return e}var k="veriton.web.split",_=`// Ready.
//
// Write or paste Triton MLIR on the left, choose a tool and arguments above,
// and press Run (or Ctrl/Cmd + Enter).
//
// Runs locally in your browser via WebAssembly.`;function a(t){let e=document.getElementById(t);if(!e)throw Error(`Missing element #${t}`);return e}var n={wasmBadge:a("wasm-badge"),workspace:a("workspace"),splitter:a("splitter"),examples:a("examples"),lines:a("lines"),highlight:a("highlight"),editor:a("ir"),editorHint:a("editor-hint"),editorMetrics:a("editor-metrics"),toolSelect:a("tool"),argsInput:a("args"),timeoutSelect:a("timeout"),runBtn:a("run"),stopBtn:a("stop"),statusBar:a("status"),verdictBadge:a("verdict"),cmdPreview:a("cmd-preview"),elapsed:a("elapsed"),output:a("output")},K=0,v=null,E=!1,R="WASM Ready",u=null,m=null,x=null;function A(){return n.toolSelect.value}function y(){let t=n.editor.value;n.highlight.innerHTML=S(t);let e=Math.max(1,t.split(`
`).length),r=[];for(let i=1;i<=e;i++)r.push(String(i));n.lines.textContent=r.join(`
`),L(),W()}function L(){let t=n.editor.value,e=n.editor.selectionStart??0,r=t.slice(0,e),i=r.split(`
`).length,l=e-r.lastIndexOf(`
`),s=t.length===0?0:t.split(`
`).length;n.editorMetrics.textContent=`Ln ${i}, Col ${l} · ${s} lines`}function W(){n.highlight.scrollTop=n.editor.scrollTop,n.highlight.scrollLeft=n.editor.scrollLeft,n.lines.scrollTop=n.editor.scrollTop}function I(){let t=A();if(t==="veriton-tv")n.editorHint.textContent="Define @src/@tgt, or enter a single function (runs Triton's default TTIR pipeline without --passes).";else if(t==="veriton-exec")n.editorHint.textContent="Symbolically execute Triton MLIR with Z3 (use --arg=<idx>=<val> to pin inputs).";else n.editorHint.textContent="Zero-Z3 evaluator: check @src/@tgt, optimize a single program, or pass --eval with --arg=<idx>=<val>."}function B(t,e){return e.some((r)=>r==="-h"||r==="--help"||r==="-help"||r==="--help-hidden"||r==="-help-hidden"||r==="--help-list"||r==="-help-list"||r==="--help-list-hidden"||r==="-help-list-hidden"||r==="--version"||r==="-version"||t!=="veriton-exec"&&(r==="--list-ops"||r==="-list-ops"))}function G(t){let e=!1;for(let r of t)if(r==="--eval"||r==="-eval")e=!0;else if(r.startsWith("--eval=")||r.startsWith("-eval=")){let i=r.slice(r.indexOf("=")+1).toLowerCase();if(i==="true"||i==="1"||i==="")e=!0;else if(i==="false"||i==="0")e=!1}return e}function C(t){let e=A(),r=N(t);if(r.error)return{tool:e,tokens:[],argv:[],display:"",files:{},error:r.error};let i=r.tokens,l={},s=[];if(!B(e,i))l["/work/input.mlir"]=n.editor.value,s.push("/work/input.mlir");let o=[e,...i,...s],c=[e,...i,...s.map((U)=>U.replace("/work/",""))].join(" ");return{tool:e,tokens:i,argv:o,display:c,files:l}}function T(){let t=C(n.argsInput.value);n.cmdPreview.textContent=t.error?t.error:t.display}function d(t,e,r){if(n.statusBar.dataset.kind=t,n.verdictBadge.textContent=e,r!==void 0)n.elapsed.textContent=r}function f(t,e){n.wasmBadge.dataset.state=t,n.wasmBadge.textContent=e}function O(t){return t<1000?`${Math.round(t)} ms`:`${(t/1000).toFixed(2)} s`}function g(t,e){let r=[];if(t)r.push(t);if(e){if(r.length>0)r.push("","--- stderr ---");r.push(e)}let i=r.join(`
`)||"(no output)",l=(s)=>s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");n.output.innerHTML=i.split(`
`).map((s)=>{let o=l(s);if(s.includes("Transformation seems to be correct!")||s.includes("All checked AxisInfo facts are sound!")||s.startsWith("DISAGREE_EQUAL")||s.startsWith("Outcome: OK")||s.includes("AXISINFO_CONCRETE_OK")||s.startsWith("Status: UB-free"))return`<span class="out-pass">${o}</span>`;if(s.includes("Transformation doesn't verify!")||s.startsWith("ERROR:")||s.startsWith("VERITON_ERROR:")||s.startsWith("EVAL_ERROR:")||s.startsWith("EVAL_UNSUPPORTED:")||s.startsWith("CONFIRMED_")||s.startsWith("Status: Always UB")||s.startsWith("Outcome: UB"))return`<span class="out-fail">${o}</span>`;if(s.startsWith("UNKNOWN:")||s.startsWith("DISAGREE_SRC_UB:")||s.startsWith("EVAL_BOUND_HIT")||s.startsWith("EVAL_APPROX:")||s.startsWith("Status: UB reachable")||s.startsWith("Return poison: reachable"))return`<span class="out-warn">${o}</span>`;if(s.startsWith("----------------------------------------")||s.startsWith("; === SMT query:")||s==="--- stderr ---")return`<span class="out-dim">${o}</span>`;return o}).join(`
`)}function X(t,e,r){if(B(t,e))return r.exit===0?["ok","OK"]:["error",`EXIT ${r.exit}`];if(r.exit===1&&!r.stdout.trim()&&r.stderr.trim())return["error","ERROR"];if(t==="veriton-tv"){if(r.exit===0)return["verified","VERIFIED"];if(r.exit===1)return["refuted","REFUTED"];if(r.stdout.includes("UNKNOWN:")||/"status"\s*:\s*"unknown"/.test(r.stdout))return["unknown","UNKNOWN"];return["error","ERROR"]}if(t==="veriton-exec"){if(r.exit===0)return["ok","DONE"];if(r.exit===1)return["refuted","UB / POISON"];if(r.stdout.includes("UNKNOWN:"))return["unknown","UNKNOWN"];return["error","ERROR"]}if(r.exit===0)return["verified","OK"];if(r.exit===1)return G(e)?["refuted","UB"]:["refuted","MISMATCH"];if(r.exit===3)return["unknown","UB"];if(r.stdout.includes("EVAL_BOUND_HIT")||r.stdout.includes("EVAL_APPROX"))return["unknown","UNKNOWN"];return["error","ERROR"]}function j(){if(m!==null)window.clearTimeout(m),m=null;if(x!==null)window.clearInterval(x),x=null}function H(){if(!u)return;u.terminate(),u=null,E=!1,f("idle","WASM Idle")}function M(){j(),v=null,n.runBtn.disabled=!1,n.stopBtn.disabled=!0}function z(){if(u)return u;return u=new Worker(new URL("./veriton.worker.124c90b85eae1d0b.js",window.location.href),{type:"module"}),u.addEventListener("message",(t)=>{let e=t.data;if(!e)return;if(e.type==="status"){if(e.phase==="loading")f("loading","Downloading WASM…"),d("running","LOADING","Fetching veriton.wasm…");else if(e.phase==="compiling"){let i=((e.downloadBytes??0)/1048576).toFixed(1);f("loading",`Compiling (${i} MB)…`),d("running","COMPILING",`Decompressing ${i} MB…`)}else if(e.phase==="ready")E=!0,R=`WASM Ready (${((e.downloadBytes??0)/1048576).toFixed(1)} MB gz)`,f("ready",R);else if(e.phase==="running"){d("running","RUNNING");let i=v;if(i&&e.id===i.id&&i.timeoutSec>0&&m===null)m=window.setTimeout(()=>{h(`Wall timeout (${i.timeoutSec}s)`)},i.timeoutSec*1000)}return}let r=v;if(!r||e.id!==r.id)return;if(M(),e.type==="error"){f("error","WASM Error"),d("error","ERROR",O(performance.now()-r.startedAt)),g("",e.message);return}if(e.type==="result"){if(E)f("ready",R);let i=e,[l,s]=X(r.tool,r.tokens,i);d(l,s,`${O(i.runMs)} · exit ${i.exit}`),g(i.stdout,i.stderr)}}),u.addEventListener("error",(t)=>{M(),H(),f("error","Worker Crashed"),d("error","ERROR","Worker error"),g("",t.message||"Unexpected Web Worker failure.")}),u}function h(t){if(!v)return;if(M(),H(),t)d("stopped","STOPPED",t),g("",`Execution terminated: ${t}`)}function b(){h();let t=C(n.argsInput.value);if(t.error){d("error","ARGS ERROR","Invalid quotes"),g("",t.error);return}let e=Number(n.timeoutSelect.value),r={id:++K,tool:t.tool,tokens:t.tokens,startedAt:performance.now(),timeoutSec:Number.isFinite(e)&&e>0?e:0};v=r,n.runBtn.disabled=!0,n.stopBtn.disabled=!1,n.cmdPreview.textContent=t.display,d("running",E?"RUNNING":"LOADING","0.0 s"),n.output.textContent=E?"Running inside WebAssembly worker…":"Downloading and compiling veriton.wasm (cached for subsequent runs)…",x=window.setInterval(()=>{let i=(performance.now()-r.startedAt)/1000;n.elapsed.textContent=`${i.toFixed(1)} s`},100),z().postMessage({type:"run",id:r.id,args:t.argv,files:t.files})}function D(t){let e=p.find((r)=>r.id===t);if(!e)return;h(),n.toolSelect.value=e.tool,n.editor.value=e.src,n.argsInput.value=e.args,y(),I(),T(),d("ready","READY","Ctrl/⌘ + Enter"),n.output.textContent=_}function Z(){try{let i=Number(localStorage.getItem(k));if(i>=25&&i<=75)n.workspace.style.setProperty("--left",`${i}%`)}catch{}let t=!1,e=(i)=>{let l=Math.min(75,Math.max(25,Math.round(i*10)/10));n.workspace.style.setProperty("--left",`${l}%`),n.splitter.setAttribute("aria-valuenow",String(Math.round(l)));try{localStorage.setItem(k,String(l))}catch{}};n.splitter.addEventListener("pointerdown",(i)=>{t=!0,n.splitter.setPointerCapture(i.pointerId),document.body.classList.add("resizing")}),n.splitter.addEventListener("pointermove",(i)=>{if(!t)return;let l=n.workspace.getBoundingClientRect();if(l.width>0)e((i.clientX-l.left)/l.width*100)});let r=()=>{if(!t)return;t=!1,document.body.classList.remove("resizing")};n.splitter.addEventListener("pointerup",r),n.splitter.addEventListener("pointercancel",r),n.splitter.addEventListener("keydown",(i)=>{let l=Number(n.splitter.getAttribute("aria-valuenow")||"50");if(i.key==="ArrowLeft")i.preventDefault(),e(l-3);else if(i.key==="ArrowRight")i.preventDefault(),e(l+3)})}function Q(){for(let t of p){let e=document.createElement("option");e.value=t.id,e.textContent=t.label,n.examples.appendChild(e)}n.examples.addEventListener("change",()=>{if(n.examples.value)D(n.examples.value)}),n.toolSelect.addEventListener("change",()=>{n.examples.value="",I(),T()}),n.editor.addEventListener("input",()=>{n.examples.value="",y()}),n.editor.addEventListener("scroll",W),n.editor.addEventListener("keyup",L),n.editor.addEventListener("click",L),n.editor.addEventListener("keydown",(t)=>{if(t.key==="Tab"){t.preventDefault();let e=n.editor.selectionStart,r=n.editor.selectionEnd,i=n.editor.value;n.editor.value=`${i.slice(0,e)}  ${i.slice(r)}`,n.editor.selectionStart=n.editor.selectionEnd=e+2,n.examples.value="",y()}}),n.argsInput.addEventListener("input",T),n.argsInput.addEventListener("keydown",(t)=>{if(t.key==="Enter"&&!t.ctrlKey&&!t.metaKey)t.preventDefault(),b()}),window.addEventListener("keydown",(t)=>{if((t.ctrlKey||t.metaKey)&&t.key==="Enter")t.preventDefault(),b()}),n.runBtn.addEventListener("click",b),n.stopBtn.addEventListener("click",()=>h("Stopped by user"))}Z();Q();n.examples.value=p[0].id;D(p[0].id);
