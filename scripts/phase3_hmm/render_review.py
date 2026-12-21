"""Build a readable offline copy of the executed notebook. All images are embedded."""
from html import escape
import re
import nbformat
from bs4 import BeautifulSoup
from nbconvert.filters import markdown2html
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter

from .execute_review import NOTEBOOK

SECTIONS=["Reproduction","Season split","Inputs and scaling","Default fits","Model selection","Frozen refit",
          "Holdout results","State interpretation","One mapped fire","Next-step diagnostic","Ecological handoff"]
CAPTIONS=[
    "Load the released environment and verify inputs",
    "Check event boundaries and build the two validation folds",
    "Construct seven features, impute and scale",
    "Reconcile the fold-specific transformations",
    "Fit the six default references",
    "Inspect covariance constraints and parameter counts",
    "Rebuild the validation ranking or repeat development",
    "Check the selected restarts and candidate scores",
    "Repeat one six-start experiment from scratch",
    "Compare fresh seeds and variance bounds",
    "Refit the selected model and verify its parameters",
    "Score every locked model and check every fire",
    "Recompute the uncertainty interval and spatial comparison",
    "Recover the ordered states and median profiles",
    "Verify transitions, overlap and state correspondence",
    "Reconstruct the 2023 example from cell assignments",
    "Filter without the suffix and align next-interval targets",
    "Recompute operating points and probability scores",
    "Sum cell arrivals by state and partition",
    "Check the sample lookup and probability sums",
]
ALTS=[
    "Chronological folds with 154 training fires through 2023 and 160 later fires. 2023 supplies 5,719 training steps.",
    "Forward validation favours twelve diagonal states. Only one of six starts qualified in the first fold.",
    "The fire-balanced score is lower. The locked model beats all reported likelihood controls on pooled holdout fires.",
    "Physical state profiles and two stability measures. S12 shows the highest assigned growth and strong label overlap.",
    "State transition probabilities and the training overlap of the twelve-state path with eight states.",
    "The May to June example shows the spatial pattern of S12 and its return after the quieter S07 sequence.",
    "Holdout precision–recall and calibration curves. Logistic regression has higher average precision.",
    "S12 spans 5.1 percent of holdout intervals and 59.6 percent of their assigned area."
]
CSS="""
:root{--ink:#15343b;--pine:#05675d;--rust:#ad431e;--muted:#526971;--rule:#d6e2df;--paper:#fff;--soft:#f2f6f5}
*{box-sizing:border-box}
html{scroll-padding-top:25px}
body{color:var(--ink);background:var(--paper);font-family:"Segoe UI",Arial,sans-serif;line-height:1.61;
 margin:0;font-size:16.5px;border-top:5px solid var(--pine)}
a{color:var(--pine);text-underline-offset:3px;text-decoration-thickness:1px}
a:hover,a:focus-visible{color:var(--rust)}
main{display:grid;grid-template-columns:215px minmax(0,980px);gap:5.5%;max-width:1370px;
 margin:auto;padding:52px 4.4% 90px;align-items:start}
article{min-width:0}
nav{position:sticky;top:25px;padding:4px 0 2px;max-height:calc(100vh - 45px);overflow:auto;
 font-size:14.2px;line-height:1.48}
nav>a,nav>div{display:block;text-decoration:none}
nav a:first-child{color:var(--pine);font-weight:720;font-size:14px;letter-spacing:.035em}
nav>div{font-size:12px;font-weight:750;letter-spacing:.11em;text-transform:uppercase;color:var(--muted);
 border-top:1px solid var(--rule);margin:23px 0 11px;padding-top:15px}
nav a{padding:6px 0;color:var(--ink)}
nav a span{font-size:12px;color:var(--rust);font-variant-numeric:tabular-nums;display:inline-block;width:28px}
nav a.doc{padding:6px 0;color:var(--pine);text-decoration:underline}
h1,h2,h3{letter-spacing:-.025em;line-height:1.15;max-width:100%;font-weight:700;text-wrap:balance}
h1{font-size:clamp(34px,4.0vw,57px);margin:14px 0 26px;max-width:830px;
 font-family:Georgia,"Times New Roman",serif;font-weight:500;color:#103e3b}
h2{border-top:1px solid var(--rule);padding-top:32px;margin:62px 0 22px;font-size:clamp(26px,2.3vw,33px)}
h3{font-size:22px;margin:37px 0 16px}
.num{color:var(--rust);display:block;letter-spacing:.12em;font-size:13px;margin-bottom:11px}
.kicker{font-size:12.5px;letter-spacing:.13em;font-weight:750;color:var(--rust);text-transform:uppercase}
.anchor-link{display:none}
p,li{max-width:855px}
p{margin:14px 0 16px}li+li{margin-top:7px}
ol,ul{padding-left:1.45em}
strong{font-weight:680}
.intro p:first-of-type{font-size:20px;line-height:1.52;max-width:804px;margin-bottom:23px}
.intro p:nth-of-type(2){background:var(--soft);border-left:4px solid var(--pine);padding:17px 21px;
 margin:23px 0;color:#143e39}
pre,code{font-family:Consolas,"Liberation Mono",monospace}
code{font-size:.89em;color:#234e59;background:var(--soft);padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}
pre{margin:0;font-size:13.5px;line-height:1.54;tab-size:4}
details{margin:20px 0 14px;border-block:1px solid var(--rule);font-size:14px;}
summary{cursor:pointer;padding:11px 1px;font-weight:600;color:var(--pine)}
summary span{font-variant-numeric:tabular-nums;margin-right:9px;color:var(--muted);font-size:12px}
details .highlight{padding:14px 16px;background:var(--soft);overflow:auto;margin:0 0 10px}
.stream{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13.5px;color:#27575b;padding:6px 0 8px}
code.output{display:block}
figure{margin:24px 0 28px;padding:0}
img{display:block;width:100%;height:auto}
.tablewrap{overflow:auto;margin:15px 0 22px}
table{width:100%;text-align:left;font-size:14.2px;line-height:1.44;border-collapse:collapse;
 font-variant-numeric:tabular-nums;border:0}
table th,table td{border:0;border-bottom:1px solid var(--rule);padding:9px 10px;vertical-align:top}
thead tr,thead th{background:#eaf3f0;color:#144a43;text-align:left;vertical-align:bottom}
tbody tr:nth-child(even){background:#f7f9f9}
table.dataframe{font-size:13.4px;text-align:right}
table.dataframe :is(td,th){padding:8px 8px}
table.dataframe thead th{text-align:right;line-height:1.28}
table.dataframe tbody td{white-space:nowrap}
table.dataframe tbody :first-child{font-weight:650}
table.dataframe tr>:first-child{text-align:left}
table.dataframe tbody tr:hover{background:#fcf0e8}
footer{display:flex;justify-content:space-between;color:var(--muted);font-size:13px;
 margin-top:41px;padding-top:15px;border-top:1px solid var(--rule)}
@media(max-width:980px){
main{display:block;padding:22px 4% 60px}
nav{position:static;max-height:none;display:flex;flex-wrap:wrap;column-gap:16px;margin:0 0 28px;
 padding-bottom:16px;border-bottom:1px solid var(--rule)}
nav>div,nav a.doc:last-child{display:none}
nav a:first-child{width:100%;padding-bottom:9px}
nav a{font-size:13.3px;padding:3px 1px}
nav a span{width:21px}
}
@media(max-width:600px){body{font-size:15.5px}
.intro p:first-of-type{font-size:17.5px}
nav{display:grid;grid-template-columns:1fr 1fr;column-gap:6px}
nav a:first-child{grid-column:1/3}
section>h2{margin-top:36px}
table{min-width:530px}
figure{overflow-x:auto}figure img{min-width:750px}
}
@media print{nav,details,footer{display:none}main{display:block;padding:0}
body{border:0;font-size:11pt}img{max-width:100%}table,table.dataframe{font-size:8.7pt}
td,th,table.dataframe :is(td,th){padding:4px;white-space:normal}
h1{font-size:28pt}h2{font-size:20pt;margin-top:28px}h1,h2,h3{break-after:avoid}
figure,tr,pre{break-inside:avoid}.tablewrap{overflow:visible}
*{print-color-adjust:exact}}
"""


def clean_html(fragment):
    """Remove notebook-specific wrappers and supply an independent scroll region for dense tables."""
    doc=BeautifulSoup(fragment,"html.parser")
    for node in doc.select("style,.anchor-link,script"):
        node.decompose()
    for t in doc.select("table"):
        t.attrs.pop("border",None)
        for tr in t.select("thead tr"):
            tr.attrs.pop("style",None)
        if "dataframe" in t.get("class",[]):
            for h in t.select("thead th"):
                if h.string:
                    h.string=h.string.replace("_"," ")
        t.wrap(doc.new_tag("div",attrs={"class":"tablewrap","tabindex":"0"}))
    return str(doc)


def render(source=NOTEBOOK):
    nb=nbformat.read(source,as_version=4)
    nbformat.validate(nb)
    formatter=HtmlFormatter(style="friendly")
    out=[f'<!doctype html><html lang="en"><head><meta charset="utf-8">',
         '<meta name="viewport" content="width=device-width,initial-scale=1">',
         '<title>Alberta wildfires • Gaussian HMM review</title><style>',
         formatter.get_style_defs(".highlight"), CSS, '</style></head><body id="top"><main>',
         '<nav aria-label="Table of contents"><a href="#top">Alberta wildfire study</a><div>Contents</div>']
    out.extend(f'<a href="#part-{n}"><span>{n:02}</span>{esc}</a>' for n,esc in enumerate(SECTIONS,1))
    out += ['<div>Review files</div>',f'<a class="doc" href="{source.name}">Executed notebook</a>',
            '<a class="doc" href="../reports/phase3_hmm/README.md">Data and model guide</a>',
            '</nav><article><section class="intro">']
    count=0
    fig=0
    section=0
    for cell in nb.cells:
        if cell.cell_type=="markdown":
            body=cell.source
            if body.startswith("# "):
                body=body.replace("**BDC 2026  /  Phase 3A  /  Gaussian hidden Markov models**","")
                body=body.replace("The [companion HTML](03_Alberta_Gaussian_HMM.html) lets you expand the code as needed.",
                                  "Expand a code row to inspect the corresponding Python.")
                out.append('<div class="kicker">BDC 2026 &nbsp; / &nbsp; Phase 3A &nbsp; / &nbsp; Gaussian hidden Markov models</div>')
            m=re.match(r"^## (\d+) · (.+)",body)
            if m:
                section=int(m.group(1))
                out.append(f'</section><section id="part-{section}"><h2><span class="num">SECTION {section:02}</span>{escape(m.group(2))}</h2>')
                body=body[m.end():].lstrip()
            out.append(clean_html(markdown2html(body)))
        elif cell.cell_type=="code":
            count+=1
            assert cell.execution_count==count
            out.append(f'<details><summary><span>PYTHON &nbsp;[{count:02}]</span>{escape(CAPTIONS[count-1])}</summary>')
            out.append(highlight(cell.source,PythonLexer(),formatter))
            out.append('</details>')
            for o in cell.outputs:
                if o.output_type=="stream":
                    assert o.name=="stdout"
                    content=o.text.strip()
                    if content.startswith(("def ","class ")):
                        out.append('<details><summary>View function source</summary>'+highlight(content,PythonLexer(),formatter)+'</details>')
                    else:
                        out.append('<pre class="stream">'+escape(content)+'</pre>')
                elif "image/png" in o.get("data",{}):
                    image=o.data["image/png"].strip()
                    out.append(f'<figure><img alt="{escape(ALTS[fig])}" src="data:image/png;base64,{image}"></figure>')
                    fig+=1
                elif "text/html" in o.get("data",{}):
                    out.append(clean_html(o.data["text/html"]))
                else:
                    assert "text/plain" in o.get("data",{}), o.output_type
                    out.append('<pre class="stream">'+escape(o.data["text/plain"])+'</pre>')
    assert count==len(CAPTIONS) and fig==len(ALTS) and section==len(SECTIONS)
    out.extend(['</section><footer><span>Alberta wildfire resilience &nbsp; / &nbsp; BDC 2026</span>',
                '<a href="#top">Back to top ↑</a></footer></article></main></body></html>'])
    content="\n".join(out)
    doc=BeautifulSoup(content,"html.parser")
    assert not doc.select("script,link[rel=stylesheet]")
    assert len(doc.select("img"))==8 and len(doc.select("section"))==12
    for a in doc.select('a[href^="#"]'):
        assert doc.find(id=a["href"][1:]), a
    target=source.with_suffix(".html")
    target.write_text(content,encoding="utf-8")
    print(target.name,len(doc.select("table")),"tables",count,"executed cells",fig,"figures")


if __name__=="__main__":
    render()

