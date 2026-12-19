"""FLEURS has no speaker ids, and its dev and test splits share speakers (measured: a dev recording's nearest test
recording is as close in voice as its nearest dev recording, 0.81 cosine, against 0.2-0.3 for strangers). Any
measurement that trains on one split and tests on the other must therefore group by speaker. This clusters every
FLEURS recording we hold by voice (speechbrain spkrec-ecapa, the model the segmenter uses) and writes
runs/lidbench/fleurs_speakers.json: {file stem: "<lang>_spk<n>"}.

    python tools/fleurs_speakers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curate.common import ROOT  # noqa: E402

OUT = ROOT / "runs" / "lidbench" / "fleurs_speakers.json"


def main(threshold: float = 0.55) -> None:
    from scipy.cluster.hierarchy import fcluster, linkage
    from speechbrain.inference.speaker import EncoderClassifier
    m = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=str(ROOT / "models" / "spkrec-ecapa"),
                                       run_opts={"device": "cuda:0" if torch.cuda.is_available() else "cpu"})
    out = {}
    for d in sorted((ROOT / "data" / "fleurs" / "audio").iterdir()):
        files = sorted(d.glob("*/*.wav"))
        E = []
        for p in files:
            x, _ = sf.read(p, dtype="float32")
            with torch.no_grad():
                e = m.encode_batch(torch.from_numpy(x[:16000 * 8]).unsqueeze(0)).squeeze().cpu().numpy()
            E.append(e / np.linalg.norm(e))
        lab = fcluster(linkage(np.stack(E), "average", metric="cosine"), 1 - threshold, "distance")
        lang = d.name.split("_")[0]
        out |= {p.stem: f"{lang}_spk{c}" for p, c in zip(files, lab)}
        sizes = np.bincount(lab)[1:]
        print(f"{d.name}: {len(files)} recordings, {len(sizes)} voices (largest {sorted(sizes)[-5:]})", flush=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
