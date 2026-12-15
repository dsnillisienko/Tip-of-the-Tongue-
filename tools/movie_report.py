import json
from movie_diagnostics import read
from movie_signals import settings


def build(folder):
    summary = read(folder / "all-summary.csv")
    ranks = read(folder / "all-ranks.csv")
    cov = {r["id"]: r for r in read(folder / "coverage.csv")}
    for r in ranks:
        c = cov[r["target"]]
        r["updated"] = c["used"]
        r["unchanged"] = str(1 - int(c["used"]))
        r["short-plots"] = str(int(int(c["orig"]) < 150))
    changes = read(folder / "paired.csv")
    data = json.dumps(
        [summary, ranks, [r for r in changes if r["k"] == "10"]], ensure_ascii=False
    ).replace("<", "\\u003c")
    (folder / "compare.html").write_text(PAGE.replace("DATA_HERE", data), encoding="utf8")


PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Поиск фильма по памяти · Сравнение</title>
<style>
*{box-sizing:border-box} body{margin:auto;padding:30px 4vw;max-width:1200px;font:15px/1.55 system-ui;color:#142e39;background:#f6f7f3}
h1{font-size:clamp(23px,4vw,43px);letter-spacing:-.045em;line-height:1.15;margin:8px 0 15px}h2{font-size:20px;margin:22px 0 8px}
small{font-weight:750;color:#07695e;letter-spacing:.12em}p{max-width:840px;margin:8px 0 16px}main{background:white;border:1px solid #d8dfdf;border-radius:15px;padding:18px;margin:15px 0}
.controls{display:flex;gap:14px;flex-wrap:wrap}label{font-size:13px;font-weight:650}select{display:block;max-width:100%;font:inherit;font-size:14px;border:1px solid #c9d6d6;border-radius:6px;background:white;color:inherit;padding:9px 12px}
.box{overflow-x:auto}table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:9px 12px;border-bottom:1px solid #e6ecea}th{color:#43616b;font-size:13px}td:first-child,th:first-child{text-align:left}td:first-child{font-weight:620}tr.active{background:#dbf3ed}tr.ctrl{background:#fff0ce}button{cursor:pointer;color:inherit;background:none;border:0;padding:2px;text-align:left;font:inherit}button:hover{text-decoration:underline}
#story{border-left:4px solid #107362;padding-left:15px;margin:16px 0}progress{width:105px;accent-color:#188570;vertical-align:middle}summary{cursor:pointer;font-weight:650} .good{color:#08624c}.bad{color:#ac4520}#pairs{max-height:320px}#leader{max-height:570px} thead{position:sticky;top:0;background:#fff}a{color:#006458}footer{color:#49626a;font-size:14px}
</style>
<small>DL FOR SEARCH　 /　 MOVIE RETRIEVAL　 /　 05</small>
<h1>Найти фильм по воспоминанию</h1>
<p>У каждого запроса один искомый фильм. Выбери метод в таблице, чтобы увидеть, какие фильмы вошли в первую десятку и какие из неё выпали.</p>
<div class="controls"><label>Выборка<select id="group"><option value="proxy">345 дополнительных</option><option value="dev">20 Dev</option><option value="no-title">338 без названия</option><option value="updated">С новым пересказом</option><option value="unchanged">Со старым пересказом</option><option value="short-plots">Короче 150 слов в CMU</option></select></label>
<label>Сравнить с<select id="baseline"><option value="base-short-rrf">Гибрид + CE из v4</option><option value="base">Гибрид без CE</option><option value="B1">Исходный BM25</option><option value="triple-z">Три ветви · z</option><option value="combined-triple">Расширенный · RRF</option><option value="base-z">Две ветви · z</option></select></label>
<label>Сортировать по<select id="sort"><option value="hit10">Hit@10</option><option value="hit100">Hit@100</option><option value="hit1">Hit@1</option><option value="target_mrr">Target MRR</option></select></label></div>
<main><div id="story"></div><details open><summary>Какие фильмы изменили результат</summary><div class="box" id="pairs"></div></details></main>
<h2>Сравнение систем</h2><p>Показано число найденных фильмов. Target MRR учитывает точную позицию цели по всем запросам. Зелёным выделен выбранный метод. Жёлтым показан метод для сравнения.</p>
<main class="box" id="leader"></main>
<footer>Дополнительные соответствия получены автоматически. Dev использован для выбора. Значения p даны для парного теста Мак-Немара на Hit@10 без поправки на множественные сравнения. Основной Test здесь не используется. <a href="README.md">Описание методов</a> · <a href="all-summary.csv">Таблица CSV</a></footer>
<script>
const [summary,records,paired]=DATA_HERE;
const by=id=>document.getElementById(id);
const escapeText=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const grid=(heads,rows)=>'<table><thead><tr>'+heads.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table>';
let current=null;
function show(){
const split=by('group').value,base=by('baseline').value,metric=by('sort').value;
const rows=summary.filter(x=>x.split===split).sort((a,b)=>b[metric]-a[metric]||b.hit100-a.hit100||b.target_mrr-a.target_mrr);
if(!current)current=rows[0].method;
const x=paired.find(r=>r.split===split&&r.method===current&&r.baseline===base);
const delta=((x.hits_new-x.hits_old)*100/x.n).toFixed(2);
by('story').innerHTML='<b>'+current+' · '+x.hits_new+' / '+x.n+' в десятке ('+(100*x.hits_new/x.n).toFixed(1)+'%)</b><br>Сравнение с '+base+'　'+(delta>0?'+':'')+delta+' п. п.　 Выигрышей '+x.wins+'　 Потерь '+x.losses+'　 p = '+Number(x.p_exact).toPrecision(3);
let subset=records.filter(r=>r.split===(split==='dev'?'dev':'proxy'));
if(split==='no-title')subset=subset.filter(r=>r.literal_title==='False');
if(split==='updated'||split==='unchanged'||split==='short-plots')subset=subset.filter(r=>r[split]==='1');
const changes=subset.filter(r=>(+r[current]<=10)!==(+r[base]<=10)).sort((a,b)=>a[current]-b[current]);
if(changes.length!==+x.wins + +x.losses)throw new Error('inconsistent counts');
by('pairs').innerHTML=changes.length?grid(['Фильм','Запрос','Было','Стало'],changes.map(r=>'<tr class="'+(+r[current]<=10?'good':'bad')+'"><td>'+escapeText(r.title)+'</td><td>'+r.qid+'</td><td>'+r[base]+'</td><td>'+r[current]+'</td></tr>')):'Состав успешных запросов совпал.';
by('leader').innerHTML=grid(['Метод','@1','@10','Доля @10','@20','@100','MRR'],rows.map(r=>'<tr class="'+(r.method===current?'active':r.method===base?'ctrl':'')+'"><td><button data-key="'+r.method+'">'+r.method+'</button></td><td>'+r.hit1+'</td><td>'+r.hit10+'</td><td><progress value="'+r.hit10+'" max="'+r.n+'"></progress> '+(100*r.hit10/r.n).toFixed(1)+'%</td><td>'+r.hit20+'</td><td>'+r.hit100+'</td><td>'+Number(r.target_mrr).toFixed(4)+'</td></tr>'));
}
by('leader').onclick=e=>{if(e.target.dataset.key){current=e.target.dataset.key;show()}};
for(const id of ['group','baseline','sort'])by(id).onchange=()=>{current=null;show()};
show();
</script></html>"""

if __name__ == "__main__":
    build(settings().parse_args().out)
