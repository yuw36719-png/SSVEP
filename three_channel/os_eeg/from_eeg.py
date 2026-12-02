"""Decode the fixed three-electrode OS-SSVEP confirmation cohorts directly from EEG."""
import argparse
import ast
import csv
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from scipy import signal
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "decoder" / "method"))
import common
import classic
from prepare_author import check_files

MONTAGE = ["POZ", "PO6", "OZ"]


@lru_cache(maxsize=105)
def eeg(dataset, who):
    # common checks the physical window, frequencies and phases against the paper's hashes.
    recording, _, frequencies, phases, _ = common.inputs(dataset, who, 3)
    return np.ascontiguousarray(recording[:, :, -125:], dtype=np.float64), frequencies, phases


def neural_model(author):
    source = author / "model.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    classifier = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MyNet")
    config = SimpleNamespace(C=3, T=125, num_class=40, Nh=4, Nm=3, dropout=.95, smooth=.01)
    namespace = dict(torch=torch, nn=nn, F=F, config=config)
    exec(compile(ast.Module(body=[classifier], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["MyNet"]


def neural_bands(raw, sections):
    filtered = []
    for b, a, zi in sections:
        pad = 3 * (max(len(b),len(a)) - 1)
        ext = np.concatenate((2*raw[..., :1] - raw[..., pad:0:-1], raw,
                              2*raw[..., -1:] - raw[..., -2:-pad-2:-1]), axis=-1)
        y = signal.lfilter(b, a, ext, axis=-1, zi=zi * ext[..., :1])[0][..., ::-1]
        y = signal.lfilter(b, a, y, axis=-1, zi=zi * y[..., :1])[0][..., ::-1]
        filtered.append(y[..., pad:-pad])
    return np.stack(filtered, axis=-3)


def normalize(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, unbiased=False, keepdim=True).clamp_min(1e-12)


@torch.inference_mode()
def neural_scores(net, raw, frequency, phase, sections, device):
    bands = neural_bands(raw.transpose(0,1,3,2), sections)
    angle = (np.arange(125)[None, :]/250*2*np.pi*frequency[:,None]+phase[:,None])[:,None,:]*np.arange(1,5)[None,:,None]
    reference = np.stack((np.sin(angle),np.cos(angle)),axis=2).reshape(40,8,125)
    selected = bands[:,:,0]
    mapping = reference[None] @ selected.swapaxes(-1,-2) @ np.linalg.pinv(selected @ selected.swapaxes(-1,-2))
    mapping = torch.as_tensor(np.ascontiguousarray(mapping, dtype="f4"), device=device)
    bands = torch.as_tensor(np.ascontiguousarray(bands, dtype="f4"), device=device)
    scores = []
    for cal in range(len(bands)):
        query = bands[[q for q in range(len(bands)) if q != cal]].flatten(0,1)
        outputs = []
        for batch in query.split(32):
            maps = mapping[cal].expand(len(batch),-1,-1,-1)
            lst = normalize(torch.einsum("bkdc,bct->bkdt", maps, batch[:,0]))
            outputs.append(sum(net(lst, normalize(batch))).cpu().numpy())
        scores.append(np.concatenate(outputs).reshape(-1,40,40))
    return np.stack(scores)


def run(args):
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("Choose an empty output directory for this run.")
    manifest = json.loads((HERE/"manifest.json").read_text(encoding="utf-8"))
    check_files(args.author, manifest["author_files"])
    sys.path.insert(0,str(args.author.resolve()))
    os.environ["SSVEP_DATA"] = str(args.data.resolve())
    sections = [tuple(np.array(values[k],dtype="f8") for k in ("b","a","zi")) for values in manifest["filters"]]
    classic.set_inputs(eeg, sections[0])
    model = neural_model(args.author)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    rows = []
    datasets = ("wang","beta") if args.dataset=="all" else (args.dataset,)
    subjects = None if args.subjects is None else {int(s) for s in args.subjects.split(",")}
    for ds in datasets:
        if subjects is not None:
            eligible = set(range(1, 71)) if ds == "beta" else set(range(1, 36)) - set(classic.DEV)
            missing = sorted(subjects - eligible)
            if missing:
                raise ValueError(f"Not confirmation participants in {ds}: {missing}. For different cohort selections run separately.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; select --device cpu or install a matching PyTorch build.")
    args.out.mkdir(parents=True,exist_ok=True)
    for ds in datasets:
        groups = classic.folds(ds)
        for fold, held in enumerate(groups):
            if ds=="wang" and fold==0:
                continue
            chosen = [i for i in held if subjects is None or i in subjects]
            if not chosen:
                continue
            donors = sorted(set(range(1,36 if ds=="wang" else 71)) - set(held))
            name = f"{ds}/L23_fold{fold}.pt"
            check_files(args.weights, {name: manifest["weights"][name]})
            checkpoint = torch.load(args.weights/name,weights_only=True,map_location="cpu")
            meta = checkpoint["settings"]
            if (meta["heldout"]!=held or meta["donors"]!=donors or meta["layouts"]!=[23] or
                meta["dataset"]!=ds or meta["fold"]!=fold or meta["masked"]):
                raise ValueError(f"Wrong OS split or montage: {name}")
            net = model().to(args.device).eval()
            net.load_state_dict(checkpoint["model"])
            sources = classic.source_library(ds, donors)
            for who in chosen:
                raw, f, p = eeg(ds, who)
                s, _ = classic.stcca(raw, classic.refsignals(f,p), sources)
                trca, tdca, _ = classic.same_branches(raw, f,p,who)
                classical = .5*(classic.unit(trca)+classic.unit(tdca)) + classic.unit(s)
                neural = neural_scores(net, raw,f,p,sections,args.device)
                scores = classic.unit(neural) + classical
                if not np.isfinite(scores).all():
                    raise ArithmeticError("Non-finite OS score")
                predicted = scores.argmax(-1).astype("u1")
                blocks = np.arange(len(raw))
                queries = np.array([blocks[blocks!=cal] for cal in blocks])
                dest = args.out/ds/f"S{who:02d}.npz"
                dest.parent.mkdir(exist_ok=True)
                np.savez_compressed(dest, dataset=ds, subject=who, model_variant="OS_selected", predicted_keys=predicted,
                                    true_keys=np.arange(40), calibration_blocks=blocks,
                                    query_blocks=queries, donors=donors, heldout=held)
                reference = manifest["expected"][f"{ds}/S{who:02d}"]
                hits = int((predicted==np.arange(40)).sum())
                exact = hashlib.sha256(predicted.tobytes()).hexdigest() == reference["key_sha256"]
                rows.append(dict(dataset=ds,subject=who,fold=fold,hits=hits,decisions=predicted.size,
                                 expected_hits=reference["hits"],exact_keys=exact))
                print(ds,who,hits,predicted.size,"exact_keys",exact,flush=True)
    if not rows:
        raise ValueError("No confirmation participants matched this selection.")
    with (args.out/"subjects.csv").open("w",newline="",encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    totals = {ds:{"hits":sum(r["hits"] for r in rows if r["dataset"]==ds),
                  "decisions":sum(r["decisions"] for r in rows if r["dataset"]==ds)}
              for ds in datasets}
    report = dict(montage=MONTAGE, participants=len(rows), cohorts=totals,
                  all_keys_match_archive=all(r["exact_keys"] for r in rows),
                  mismatched_subjects=[f"{r['dataset']}/S{r['subject']:02d}" for r in rows if not r["exact_keys"]])
    (args.out/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report),flush=True)
    return 0 if report["all_keys_match_archive"] else 1


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="Parent of wang/ and beta/ EEG directories")
    parser.add_argument("--author",type=Path,required=True,help="Pinned upstream One-shot-SSVEP-classification directory")
    parser.add_argument("--weights",type=Path,required=True,help="Parent of wang/ and beta/ L23 OS checkpoints")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--dataset",choices=["all","wang","beta"],default="all")
    parser.add_argument("--subjects",help="Optional comma-separated confirmation participant IDs")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    sys.exit(run(parser.parse_args()))
