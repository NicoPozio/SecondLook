"""Prova il login con una foto e una frase vere della raccolta, senza webcam (Fase 8).

USO (dalla cartella SecondLook, dopo build_gallery.py e calibrate_demo.py)
    uv run python scripts/try_login.py s14                   registrato, foto normale
    uv run python scripts/try_login.py s02 --bad             registrato, webcam scadente
    uv run python scripts/try_login.py s13 --bad --unknown   lo stesso, tolto dalla gallery

COSA FA
    prende la prima foto della SESSIONE 2 di quella persona, la passa ad ArcFace e a login.Login;
    se il sistema chiede la frase, usa la sua prima ripetizione valida della sessione 2.
    E' lo stesso codice che usa il server della demo.
"""

from __future__ import annotations

import argparse
import json
import time

from secondlook import REPO_ROOT
from secondlook.app.demo import load_embedder, load_login
from secondlook.eval.datasets import read_manifest
from secondlook.face import load_image
from secondlook.login import Login, face_embedding

OUTCOME = {"accepted": "ENTRA", "rejected": "RIFIUTATO", "phrase": "SCRIVI LA FRASE"}


def show(a: dict) -> None:
    d = a["details"]
    print(f"  esito      {OUTCOME[a['outcome']]}" + (f" come {a['person']}" if a["person"] else ""))
    print(f"  motivo     {a['reason']}")
    if "s_key" in d:
        print(f"  keystroke  distanza {d['s_key']:.0f} dal template di {d['candidate']}")
        print(f"  fusione    {d['w']:.1f} x {d['n_face']:.3f} + {1 - d['w']:.1f} x {d['n_key']:.3f} = {d['s_fused']:.3f}")
    else:
        print("  classifica " + "   ".join(f"{n} {x:.3f}" for n, x in d["ranking"][:3]))
        print(f"  phi        {d['phi']:.3f}   (confine {d['phi_bar']:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("person", help="codice, es. s14")
    parser.add_argument("--bad", action="store_true", help="simula la webcam scadente")
    parser.add_argument("--unknown", action="store_true", help="toglie la persona dalla gallery")
    args = parser.parse_args()

    demo_login, users = load_login()
    login = Login(users.base, demo_login.config)                 # solo i 18, senza i registrati dal vivo
    if args.person not in login.gallery.people:
        raise SystemExit(f"{args.person} non e' in gallery: {' '.join(login.gallery.people)}")
    if args.unknown:
        login = Login(login.gallery.without(args.person), login.config)
    rows = [r for r in read_manifest(REPO_ROOT / "data" / "own_all" / "manifest.csv")
            if r["subject_id"] == args.person and r["session"] == "2"]
    print("carico ArcFace...", flush=True)
    start = time.time()
    embedder = load_embedder()
    print(f"pronto in {time.time() - start:.0f} secondi")

    photo = next(r for r in rows if r["trait"] == "face")
    print(f"\nFOTO {photo['sample_id']}" + ("  webcam scadente" if args.bad else "")
          + ("  (tolto dalla gallery)" if args.unknown else ""))
    start = time.time()
    embedding, _ = face_embedding(embedder, load_image(REPO_ROOT / photo["path"]), args.bad)
    answer = login.start(embedding)
    print(f"  tempo      {time.time() - start:.1f} secondi")
    show(answer)
    if answer["outcome"] != "phrase":
        return
    for r in rows:
        if r["trait"] == "keystroke":
            rec = json.loads((REPO_ROOT / r["path"]).read_text(encoding="utf-8"))
            if rec["valid"]:
                print(f"\nFRASE {r['sample_id']}")
                show(login.finish(answer["ticket"], rec["events"]))
                return


if __name__ == "__main__":
    main()
