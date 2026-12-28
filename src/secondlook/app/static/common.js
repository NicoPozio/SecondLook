"use strict";
// Pezzi usati da tutte e due le pagine della demo: demo.js (login) e register.js (registrazione).

const $ = (id) => document.getElementById(id);

function messaggio(testo, errore = false) {
  $("messaggio").textContent = testo;
  $("messaggio").className = errore ? "errore" : "";
}

async function manda(url, opzioni = {}) {
  // Restituisce la risposta, oppure lancia un errore con lo stato HTTP (422 = riprova, 410 = scaduto).
  const r = await fetch(url, { method: "POST", ...opzioni });
  const j = await r.json().catch(() => ({}));
  if (r.ok) return j;
  const err = new Error(typeof j.detail === "string" ? j.detail : "errore del server " + r.status);
  err.stato = r.status;
  throw err;
}

const json = (dati) => ({ headers: { "Content-Type": "application/json" }, body: JSON.stringify(dati) });

async function accendiWebcam(video) {
  video.srcObject = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });   // come nella raccolta
  // Si aspetta la prima immagine: prima di allora la foto sarebbe vuota.
  if (video.readyState < 2) await new Promise((ok) => video.addEventListener("loadeddata", ok, { once: true }));
}

async function scatta(video, foto) {
  // Copia il fotogramma nel canvas `foto` e lo restituisce come JPEG (non a specchio).
  foto.width = video.videoWidth;
  foto.height = video.videoHeight;
  foto.getContext("2d").drawImage(video, 0, 0);
  return new Promise((ok) => foto.toBlob(ok, "image/jpeg", 0.92));
}

function ascoltaFrase(campo, fine) {
  // Registra i tasti con le STESSE regole della raccolta (capture.js): altrimenti i tempi non si
  // potrebbero confrontare. Alla fine (Invio rilasciato) chiama fine(eventi).
  // Restituisce la funzione che svuota il campo e ricomincia.
  let eventi = [], premuti = new Set(), iniziato = false;
  const azzera = () => {
    eventi = [];
    premuti = new Set();
    iniziato = false;
    campo.value = "";
  };
  campo.addEventListener("keydown", (e) => {
    if (e.repeat) return;                            // tasto tenuto giu': non e' una pressione vera
    if (!iniziato) {
      if (e.key.length !== 1) return;                // Tab, Shift, Invio prima di scrivere: ignorati
      iniziato = true;
    }
    premuti.add(e.code);
    eventi.push({ type: "down", key: e.key, code: e.code, t: e.timeStamp });   // tempo grezzo
  });
  campo.addEventListener("keyup", (e) => {
    if (!premuti.has(e.code)) return;
    premuti.delete(e.code);
    eventi.push({ type: "up", key: e.key, code: e.code, t: e.timeStamp });
    if (e.key === "Enter") fine(eventi);
  });
  campo.addEventListener("paste", (e) => e.preventDefault());
  campo.addEventListener("drop", (e) => e.preventDefault());
  return azzera;
}
