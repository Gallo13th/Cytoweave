"""Standalone read-only browser for local EV2 exports."""
import csv
import json

HEADER = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>EGFR · EV2 原始表</title>
<style>
body{font:15px system-ui;color:#153442;background:#f4f7f8;margin:2rem}
a{color:#00695c} input,button{font:inherit;padding:.5em;border:1px solid #bbcacf;border-radius:6px}
input{width:35%} section{max-height:70vh;overflow:auto;background:white;margin-top:1em}
table{border-spacing:0;font-size:13px}th,td{padding:8px;white-space:nowrap;text-align:left}
tr:nth-child(even){background:#edf3f6}th{position:sticky;top:0;background:#124555;color:white}
</style><a href="index.html">返回预测报告</a> · <a href="EV2.xlsx">原始工作簿</a>
<h2>Chang 等 · PXD062515 · EV2 · CC BY 4.0</h2>
<p>excel_row 对应原表行号。R2 为 R2HaPpY，Fe 为 FeIMAC。空白保留原状。</p>
<select id="method"></select> <input id="query" type="search" placeholder="搜索任意列，如 P00533_Y1110">
<button id="prev">上一页</button> <button id="next">下一页</button> <span id="info"></span>
<section><table><thead></thead><tbody></tbody></table></section>
<script type="application/json" id="data">"""
FOOTER = """</script><script>
const $=s=>document.querySelector(s), data=JSON.parse($('#data').textContent)
for(const name of Object.keys(data)) $('#method').add(new Option(name,name))
let rows=[], page=0, timer
function append(parent,row,tag){
  const tr=document.createElement('tr')
  for(const val of row){
    const td=document.createElement(tag)
    td.textContent=val
    tr.append(td)
  }
  parent.append(tr)
}
function draw(){
  const pages=Math.max(1,Math.ceil(rows.length/50))
  $('tbody').replaceChildren()
  for(const r of rows.slice(50*page,50*page+50)) append($('tbody'),r,'td')
  $('#prev').disabled=page===0
  $('#next').disabled=page>=pages-1
  $('#info').textContent=rows.length+' 行 · '+(page+1)+' / '+pages+' 页'
}
function filter(){
  const table=data[$('#method').value], q=$('#query').value.trim().toLowerCase()
  $('thead').replaceChildren()
  append($('thead'),table[0],'th')
  rows=q ? table.filter((r,i)=>i>0 && r.some(v=>v.toLowerCase().includes(q))) : table.slice(1)
  page=0
  draw()
}
$('#prev').onclick=()=>{page--;draw()}
$('#next').onclick=()=>{page++;draw()}
$('#method').onchange=filter
$('#query').oninput=()=>{clearTimeout(timer);timer=setTimeout(filter,250)}
filter()
</script></html>"""


def write_view(root, name, files, *, header=HEADER):
    with (root / (name + ".html")).open("w") as out:
        out.write(header + "{")
        for i, file in enumerate(files):
            out.write(("," if i else "") + json.dumps(file) + ":[")
            with (root / (file + ".tsv")).open(newline="") as stream:
                for j, row in enumerate(csv.reader(stream, delimiter="\t")):
                    out.write(("," if j else "") + json.dumps(row).replace("<", "\\u003c"))
            out.write("]")
        out.write("}" + FOOTER)


def build_views(root):
    for method in ("R2", "Fe"):
        write_view(root, method, [method])
    write_view(root, "panel", ["R2_panel", "Fe_panel"])
