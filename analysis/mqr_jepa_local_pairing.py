"""Compare the two common arms of the completed episode-local panel with the locked E1 run."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_published_pairing as pairing
from analysis import mqr_jepa_paired_receipts as receipts
from analysis.mqr_jepa_intact_audit import EVAL, TRAIN, check, read
from experiments import mqr_jepa_local_live as run
from experiments import mqr_jepa_pusht_arrivals as frames


def compare(main: str, local: str) -> dict:
    folder = run.directory("published",None)
    a = run.panel.selection(pairing.BASE,main)
    b = run.panel.selection(folder,local)
    e1 = run.panel.filenames(run.panel.validate_lock(a))
    cfg = b["design"]
    files = {run.filename(cfg,w,d,m) for w,d,m in product(TRAIN,EVAL,run.ARMS)}
    check(len(e1)==288 and len(files)==144 and cfg==run.setup("published")[0],"Unexpected design")
    for home,names in ((pairing.BASE,e1),(folder,files)):
        check({path.name for path in home.glob("official-*.json")}==set(names)
              and (home/"summary.json").is_file(),"Incomplete public group")
    old = read(pairing.BASE/"summary.json")
    new = read(folder/"summary.json")
    receipts.check_primary(old,e1,pairing.BASE)
    check(new["selection"]==local
          and len(new["records"])==900 and new["inputs"]=={k:run.e1.sha256_file(folder/k) for k in files},
          "Unverified original or matched evaluation")
    pairs = {}
    for w,d,m in product(TRAIN,EVAL,run.COMMON):
        name = run.filename(cfg,w,d,m)
        run.panel.bind_cell(pairing.BASE,name,main)
        direct = read(pairing.BASE/name)
        run.panel.validate_row(a,direct,e1[name])
        repeated = run.validate(folder,local,cfg,w,d,m)
        pairs[name] = dict(previous=run.e1.sha256_file(pairing.BASE/name),replay=new["inputs"][name],
                           **receipts.shared(direct,repeated))
    return dict(code=run.e1.sha256_file(Path(__file__)),receipt_code=run.e1.sha256_file(Path(receipts.__file__)),
                e1=main,local=local,pairs=pairs,
                unique_slot_weight_combinations=900,
                parents=[run.e1.sha256_file(p/"summary.json") for p in (pairing.BASE,folder)])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1",required=True)
    parser.add_argument("--local",required=True)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    result = compare(args.e1,args.local)
    frames.save(run.directory("published",None)/"e1_pairing.json",result,args.verify)
    print("Verified common arms",len(result["pairs"]))
