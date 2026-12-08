"""Local review page for fresh outputs; no automatic Human evaluation labels."""
import html
from pathlib import Path


def write_review(output,nodes):
    cards = []
    for nid,node in nodes.items():
        parent = nodes[node['parent_node']] if node['parent_node'] else None
        before = f'<img loading="lazy" src="{html.escape(parent["image_path"],quote=True)}" alt="before">' if parent else ''
        cards.append(f'<section data-id="{html.escape(nid,quote=True)}"><h3>{html.escape(nid)}</h3>'
            f'<p>{html.escape(str(node["incoming_action"] or "original"))}</p>{before}'
            f'<img loading="lazy" src="{html.escape(node["image_path"],quote=True)}" alt="after">'
            '<p>실제 개수 <input type="number" min="0" name="observed_count"> '
            '셀 수 있나? <select name="countable"><option></option><option>yes</option><option>no</option></select> '
            '품질 정상? <select name="quality_ok"><option></option><option>yes</option><option>no</option></select></p></section>')
    page = '<!doctype html><html lang="ko"><meta charset="utf-8"><title>Human evaluation</title>'
    page += '<style>body{font:18px sans-serif;max-width:1100px;margin:auto}section{border-top:1px solid #ccc;padding:20px}img{width:40%;margin:5px}input{width:80px}button{padding:12px;position:sticky;top:0}</style>'
    page += '<h1>Human evaluation</h1><p>개수, 물체 모양·스타일, 기존 대상·배경 보존을 확인하세요. 삭제하기로 한 대상은 보존 판정에서 제외합니다. 빈칸은 미판정입니다.</p><button onclick="download()">CSV 다운로드</button>'
    page += ''.join(cards)
    page += '''<script>
function download(){const lines=[['node_id','observed_count','countable','quality_ok']];
document.querySelectorAll('section').forEach(s=>lines.push([s.dataset.id,...['observed_count','countable','quality_ok'].map(k=>s.querySelector('[name='+k+']').value)]));
const csv=lines.map(r=>r.map(x=>'"'+x.replaceAll('"','""')+'"').join(',')).join('\\n');
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+csv],{type:'text/csv;charset=utf-8'}));a.download='human_review.csv';a.click();URL.revokeObjectURL(a.href);}
</script></html>'''
    (Path(output)/'review.html').write_text(page,encoding='utf-8')
