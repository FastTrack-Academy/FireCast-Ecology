"""Execute the review in a clean local kernel, verify every output and save the complete notebook."""
import argparse
import base64
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/"reports/phase3_hmm/.cache"
NOTEBOOK=ROOT/"notebooks/03_Alberta_Gaussian_HMM.ipynb"


def execute(source):
    for var,directory in (("JUPYTER_RUNTIME_DIR","jupyter"),("MPLCONFIGDIR","mpl"),("IPYTHONDIR","ipython"),
                          ("JUPYTER_CONFIG_DIR","jconf"),("JUPYTER_DATA_DIR","jdata")):
        folder=CACHE/directory
        folder.mkdir(exist_ok=True,parents=True)
        os.environ[var]=str(folder)
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"
    if sys.platform=="win32":
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    import nbformat as nbf
    from nbclient import NotebookClient
    nb=nbf.read(source,as_version=4)
    nbf.validate(nb)
    client=NotebookClient(nb,kernel_name="python3",timeout=1800,startup_timeout=45,allow_errors=False,
                          record_timing=False,resources={"metadata":{"path":str(ROOT)}})
    try:
        client.execute()
    except Exception:
        nbf.write(nb,CACHE/"partial_execution.ipynb")
        raise
    code=[c for c in nb.cells if c.cell_type=="code"]
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    sample=[]
    for c in code:
        for o in c.outputs:
            if o.output_type=="error" or o.get("name")=="stderr":
                raise RuntimeError(f"{c.id} unexpected output: {str(o)[:600]}")
            png=o.get("data",{}).get("image/png")
            if png:
                content=base64.b64decode(png)
                assert content.startswith(b"\x89PNG") and len(content)>15000
                sample.append((c.id,len(content)))
                (CACHE/f"executed_{len(sample)}.png").write_bytes(content)
    assert len(sample)==8, sample
    nbf.validate(nb)
    NOTEBOOK.parent.mkdir(parents=True,exist_ok=True)
    nbf.write(nb,NOTEBOOK)
    reloaded=nbf.read(NOTEBOOK,as_version=4)
    nbf.validate(reloaded)
    print(f"Validated {len(nb.cells)} cells, {len(code)} executed code cells and {len(sample)} figures.")
    print(NOTEBOOK)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--staged",action="store_true",help="Run the locally staged draft instead")
    args=ap.parse_args()
    execute(CACHE/"03_source.ipynb" if args.staged else NOTEBOOK)

