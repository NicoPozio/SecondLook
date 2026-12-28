"""Il vettore completo di una foto, e le foto di login rovinate apposta.

PERCHE'
    La parte lenta e' far passare una foto nelle reti. Con photo_vector si fa UNA volta sola e si
    salva tutto in un vettore solo: ArcFace, LBP, qualita' e MagFace, dallo stesso ritaglio.

    Con foto buone ArcFace non sbaglia quasi mai, quindi lo step-up non avrebbe niente da
    salvare. degrade riduce la risoluzione della foto di LOGIN (mai quella della gallery), per
    vedere cosa succede quando il volto e' in difficolta': persona lontana, webcam scadente.

COSA C'E' IN QUESTO FILE
    PARTS           dove sta ogni pezzo dentro il vettore: {"arcface": (0, 512), ...}
    VECTOR_SIZE     quanti numeri in tutto (3409)
    degrade         riduce la risoluzione di una foto
    degrade_factor  di quanto ridurla perche' il volto diventi largo tot pixel
    photo_vector    da una foto al vettore di 3409 numeri

MAPPA DELLE CHIAMATE
    photo_vector -> FaceEmbedder.quality_inputs, embed_crop, lbp_descriptor, quality_measures, MagFace
    Chi usa questo file da fuori: scripts/embed_own.py, scripts/eval_own.py, login.py,
    tests/test_vector.py
"""

from __future__ import annotations

import numpy as np

PARTS = {"arcface": (0, 512), "lbp": (512, 512 + 2891), "quality": (3403, 3408), "magface": (3408, 3409)}
VECTOR_SIZE = 3409


def degrade(img: np.ndarray, factor: int) -> np.ndarray:
    """Riduce la risoluzione: rimpicciolisce di `factor` e riporta alla dimensione originale.

    COME LO CALCOLA IL CODICE
        cv2.resize a (larghezza / factor, altezza / factor) facendo la media dei pixel
        (INTER_AREA), poi di nuovo alla dimensione originale (INTER_LINEAR): l'immagine
        ha la stessa grandezza ma i dettagli di una foto piccola, come un volto lontano
        dalla webcam o una webcam scadente.

    ESEMPIO : foto LFW 250 x 250, factor 8 -> 31 x 31 -> di nuovo 250 x 250;
              il volto, largo circa 110 pixel, ne conserva il dettaglio di circa 13
    INPUT       : img = foto BGR; factor = intero >= 1 (1 = nessuna degradazione)
    RESTITUISCE : foto BGR della stessa dimensione
    CHIAMATA DA : scripts/embed_own.py, tests/test_vector.py
    """
    import cv2

    if factor <= 1:
        return img
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def degrade_factor(width: int, target: int) -> int:
    """Di quante volte ridurre la foto perche' il volto diventi largo `target` pixel.

    ESEMPIO : degrade_factor(250, 13) = 19;  degrade_factor(10, 13) = 1 (gia' piu' piccolo)
    """
    return max(1, int(round(width / target)))


def photo_vector(img: np.ndarray, embedder, magface, select: str = "largest") -> np.ndarray:
    """Tutto quello che serve di una foto, con UN solo rilevamento del volto.

    COME LO CALCOLA IL CODICE
        embedder.quality_inputs: rilevamento, ritaglio allineato 112 x 112, 5 e 106 punti;
        poi dallo STESSO ritaglio:
            posizioni    0..511    ArcFace   (embedder.embed_crop, uguale a embed)
            posizioni  512..3402   LBP       (lbp_descriptor, 2891 numeri)
            posizioni 3403..3407   qualita'  [roll, yaw, r, SI, SY] (quality_measures)
            posizione  3408        MagFace   (lunghezza del vettore)
        Se il volto non viene trovato: tutto nan (quel login viene rifiutato).

    INPUT       : img = foto BGR (originale o gia' degradata); embedder = FaceEmbedder(landmarks=True);
                  magface = face.magface.MagFace()
    RESTITUISCE : array float32 di 3409 numeri
    CHIAMA      : FaceEmbedder.quality_inputs, embed_crop, lbp_descriptor, quality_measures,
                  MagFace.magnitude
    CHIAMATA DA : scripts/embed_own.py
    """
    from secondlook.face.lbp import lbp_descriptor
    from secondlook.face.quality import quality_measures

    out = np.full(VECTOR_SIZE, np.nan, dtype=np.float32)
    try:
        crop, kps5, lm106 = embedder.quality_inputs(img, select=select)
    except ValueError:                                           # nessun volto trovato
        return out
    out[0:512] = embedder.embed_crop(crop)
    out[512:3403] = lbp_descriptor(crop)
    out[3403:3408] = quality_measures(crop, kps5, lm106)
    out[3408] = magface.magnitude(crop)
    return out
