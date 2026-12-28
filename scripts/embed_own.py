"""Calcola una volta sola i vettori di tutte le foto della NOSTRA raccolta (Fasi 2, 5, 6b e 7).

PERCHE'
    La parte lenta e' far passare le foto nelle reti (rilevamento, ArcFace, MagFace). Qui la si
    fa una volta e si salva; scripts/eval_own.py poi legge i vettori e in pochi secondi
    calcola tutti i risultati.

USO (dalla cartella SecondLook, dopo tools/merge_collections.py)
    uv run python scripts/embed_own.py
    (450 foto: circa un'ora e mezza su un portatile)

COSA FA
    1. foto ORIGINALI (tutte, sessione 1 e 2): un vettore per foto con dentro
           ArcFace (512 numeri), LBP (2891), qualita' SP/SI/SY (5), MagFace (1)
       e' la stessa funzione usata per LFW: eval.simulated.login_vector
    2. foto di login ROVINATE (solo sessione 2), per tre livelli: il volto viene ridotto a
       13, 11 e 9 pixel di larghezza e poi riportato alla dimensione di partenza. Sono le stesse
       larghezze dei login LFW a 1/8, 1/10 e 1/12, quindi i risultati si possono confrontare.
       La gallery (sessione 1) non viene mai rovinata.

    ESEMPIO del punto 2 : foto con il volto largo 250 pixel, livello 13
        fattore = 250 / 13 = 19.2 -> 19;  la foto 1280 x 720 diventa 67 x 37 e poi torna 1280 x 720

COSA SCRIVE (data/ e' esclusa da git: i vettori sono dati biometrici)
    data/own_results/vectors.npz            foto originali
    data/own_results/vectors_px13.npz ...   login rovinati
    data/own_results/face_width.json        larghezza del volto in ogni foto, in pixel
    Se lo si interrompe, al riavvio riparte da dove era arrivato.

MAPPA DELLE CHIAMATE
    main -> face_width, eval.simulated.degrade, eval.simulated.login_vector, EmbeddingCache
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from secondlook import REPO_ROOT
from secondlook.eval.datasets import read_manifest
from secondlook.eval.matrices import EmbeddingCache
from secondlook.eval.simulated import degrade, login_vector

LEVELS = (13, 11, 9)          # larghezza del volto in pixel nei login rovinati
OUT = REPO_ROOT / "data" / "own_results"


def degrade_factor(width: int, target: int) -> int:
    """Di quante volte ridurre la foto perche' il volto diventi largo `target` pixel.

    ESEMPIO : degrade_factor(250, 13) = 19;  degrade_factor(10, 13) = 1 (gia' piu' piccolo)
    """
    return max(1, int(round(width / target)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-minutes", type=float, default=None, help="si ferma dopo questi minuti (poi si rilancia)")
    args = parser.parse_args()
    from secondlook.face import FaceEmbedder, load_image
    from secondlook.face.magface import MagFace

    rows = [r for r in read_manifest(REPO_ROOT / "data" / "own_all" / "manifest.csv") if r["trait"] == "face"]
    logins = [r for r in rows if r["session"] == "2"]
    OUT.mkdir(parents=True, exist_ok=True)
    width_file = OUT / "face_width.json"
    width = json.loads(width_file.read_text()) if width_file.exists() else {}

    # (riga del manifest, livello): prima tutte le originali, poi i login rovinati
    caches = {None: EmbeddingCache(OUT / "vectors.npz")}
    caches.update({px: EmbeddingCache(OUT / f"vectors_px{px}.npz") for px in LEVELS})
    todo = [(r, None) for r in rows] + [(r, px) for px in LEVELS for r in logins]
    todo = [(r, px) for r, px in todo if r["sample_id"] not in caches[px].vectors]
    if not todo:
        print("tutti i vettori sono gia' calcolati")
        return
    print(f"{len(todo)} foto da calcolare", flush=True)

    embedder, magface = FaceEmbedder(landmarks=True), MagFace(REPO_ROOT / "data" / "models")
    start = time.time()

    def save():
        for c in caches.values():
            if c.vectors:
                c.save()
        width_file.write_text(json.dumps(width, indent=0, sort_keys=True))

    for n, (r, px) in enumerate(todo, start=1):
        name = r["sample_id"]
        img = load_image(REPO_ROOT / r["path"])
        if name not in width:
            box = embedder._detect_and_choose(img, "largest")[3].bbox
            width[name] = int(box[2] - box[0])
        if px is not None:
            img = degrade(img, degrade_factor(width[name], px))
        caches[px].vectors[name] = login_vector(img, embedder, magface, select="largest")
        minutes = (time.time() - start) / 60
        stop = args.max_minutes is not None and minutes > args.max_minutes
        if n % 20 == 0 or n == len(todo) or stop:
            save()
            print(f"  {n}/{len(todo)}  (mancano ~{minutes / n * (len(todo) - n):.0f} min)", flush=True)
        if stop:
            return


if __name__ == "__main__":
    main()
