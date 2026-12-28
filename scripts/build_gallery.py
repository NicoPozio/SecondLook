"""Costruisce la gallery della demo dalla nostra raccolta (Fase 8).

USO (dalla cartella SecondLook, dopo tools/merge_collections.py e scripts/embed_own.py)
    uv run python scripts/build_gallery.py          (pochi secondi)

COSA FA
    1. prende solo la SESSIONE 1 di ogni persona: e' la registrazione
    2. volto: legge i vettori gia' calcolati da embed_own.py e tiene i 512 numeri di ArcFace
    3. keystroke: legge le 10 ripetizioni valide e ne fa il template (91 medie + 91 variabilita')
    4. salva tutto in data/demo/gallery.npz
    5. controllo: prova i login della SESSIONE 2 e conta quanti trovano la persona giusta

COSA SCRIVE
    data/demo/gallery.npz       (data/ e' esclusa da git: sono dati biometrici)

MAPPA DELLE CHIAMATE
    main -> build -> Gallery.add;  main -> check -> Gallery.rank, Gallery.key_distance
"""

from __future__ import annotations

import numpy as np

from eval_own import Own, load_own, part
from secondlook import REPO_ROOT
from secondlook.gallery import Gallery

GALLERY_FILE = REPO_ROOT / "data" / "demo" / "gallery.npz"


def build(own: Own) -> Gallery:
    """La gallery con tutte le persone della raccolta, dalla sola sessione 1."""
    gallery = Gallery({}, {})
    for p in own.people:
        gallery.add(p, part(own.face[None][p, 1], "arcface"), own.key[p, 1])
    return gallery


def check(own: Own, gallery: Gallery) -> dict:
    """Prova i login della sessione 2: la persona giusta e' la piu' vicina?"""
    face = [(p, gallery.rank(v)) for p in own.people for v in part(own.face[None][p, 2], "arcface")]
    key = [(p, min(gallery.people, key=lambda q: gallery.key_distance(q, x)))
           for p in own.people for x in own.key[p, 2]]
    return {
        "face": (sum(names[0] == p for p, (names, _) in face), len(face)),
        "key": (sum(q == p for p, q in key), len(key)),
        "d1": float(np.mean([d[0] for _, (_, d) in face])),
        "d2": float(np.mean([d[1] for _, (_, d) in face])),
    }


def main() -> None:
    own = load_own()
    if None not in own.face:
        raise SystemExit("mancano i vettori delle foto: prima lanciare scripts/embed_own.py")
    build(own).save(GALLERY_FILE)
    gallery = Gallery.load(GALLERY_FILE)                          # si controlla il FILE, non la memoria
    print(f"persone          {len(gallery.people)}: {' '.join(gallery.people)}")
    print(f"embedding volto  {sum(len(v) for v in gallery.faces.values())}")
    print(f"template         {len(gallery.keys)}, da {gallery.keys[gallery.people[0]].mean.size} tempi")
    print(f"salvata in       {GALLERY_FILE.relative_to(REPO_ROOT)}  ({GALLERY_FILE.stat().st_size / 1024:.0f} KB)")
    c = check(own, gallery)
    print("\ncontrollo con i login della sessione 2")
    print(f"  volto: persona giusta al primo posto       {c['face'][0]} su {c['face'][1]}")
    print(f"  volto: distanza media del primo / secondo  {c['d1']:.3f} / {c['d2']:.3f}")
    print(f"  keystroke: template giusto il piu' vicino  {c['key'][0]} su {c['key'][1]}")


if __name__ == "__main__":
    main()
