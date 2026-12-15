"use strict"; // modalita' rigorosa: JavaScript segnala piu' errori invece di ignorarli

// ---------- Costanti del protocollo (formato_keystroke.md) ----------
const FRASE = "ogni persona scrive a modo suo"; // deve essere identica a PHRASE in keystroke/features.py
const N_FOTO = 5;       // foto per sessione (la guida dice 5-8)
const N_PROVA = 2;      // ripetizioni di prova: NON vengono salvate
const N_VALIDE = 10;    // ripetizioni valide da salvare per sessione (deciso dal gruppo)
const ISTRUZIONI = [    // una posa per foto, cosi' c'e' un po' di variabilita'
  "Guarda dritto verso la webcam.",
  "Guarda dritto, con un leggero sorriso.",
  "Ruota la testa un poco a sinistra.",
  "Ruota la testa un poco a destra.",
  "Guarda dritto, espressione neutra.",
];

// ---------- Stato dell'app ----------
let soggetto = "";      // codice del soggetto, es. "s07"
let sessione = 1;       // 1 oppure 2
let stream = null;      // il flusso video della webcam
let nFoto = 0;          // foto gia' salvate

let eventi = [];        // eventi keydown/keyup della ripetizione in corso
let iniziato = false;   // true dopo il primo carattere vero
let premuti = new Set();// tasti attualmente premuti (per abbinare ogni keyup al suo keydown)
let usatoBackspace = false;
let testoScritto = "";  // testo nel campo nel momento in cui si preme Invio
let nProve = 0;
let nValide = 0;

// ---------- Scorciatoie ----------
const $ = (id) => document.getElementById(id);

function mostra(id) {
  // Nasconde tutte le schermate e mostra solo quella richiesta.
  for (const s of document.querySelectorAll("section")) s.hidden = true;
  $(id).hidden = false;
}

function nomeBrowser() {
  // Es. "Chrome 157". Edge contiene anche "Chrome" nel suo testo, quindi si controlla per primo.
  const ua = navigator.userAgent;
  let m;
  if ((m = ua.match(/Edg\/(\d+)/))) return "Edge " + m[1];
  if ((m = ua.match(/Firefox\/(\d+)/))) return "Firefox " + m[1];
  if ((m = ua.match(/Chrome\/(\d+)/))) return "Chrome " + m[1];
  return ua;
}

async function messaggioErrore(r) {
  // FastAPI mette il motivo in "detail": testo per i nostri errori, lista per quelli di validazione.
  try {
    const j = await r.json();
    if (typeof j.detail === "string") return j.detail;
  } catch (_) { /* risposta non JSON */ }
  return "errore del server " + r.status;
}

// ---------- Schermata 1: consenso ----------
$("accetto").addEventListener("change", () => {
  $("vai-consenso").disabled = !$("accetto").checked;
});
$("vai-consenso").addEventListener("click", () => mostra("dati"));

// ---------- Schermata 2: dati del soggetto ----------
$("vai-dati").addEventListener("click", async () => {
  soggetto = $("soggetto").value.trim();
  sessione = Number($("sessione").value);
  if (soggetto === "") {                             // senza codice l'indirizzo sarebbe /api/subject/ (404)
    $("err-dati").textContent = "Scrivi il codice che ti ha dato il gruppo, es. s07.";
    return;
  }
  // Chiede al server se il codice va bene su QUESTO pc (formato s07 e blocco della postazione),
  // PRIMA di accendere la webcam: un codice sbagliato si scopre subito.
  try {
    const r = await fetch("/api/subject/" + encodeURIComponent(soggetto));
    if (!r.ok) {
      $("err-dati").textContent = "Codice non valido: " + (await messaggioErrore(r));
      return;
    }
  } catch (err) {
    $("err-dati").textContent = "Server non raggiungibile: " + err.message;
    return;
  }
  $("err-dati").textContent = "";
  try {
    // Chiede il permesso alla webcam. Funziona solo su localhost o HTTPS.
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (err) {
    $("err-dati").textContent = "Webcam non disponibile: " + err.message;
    return;
  }
  $("video").srcObject = stream;
  $("istruzione-foto").textContent = ISTRUZIONI[0];
  $("conta-foto").textContent = `Foto 1 di ${N_FOTO}`;
  mostra("foto");
});

// ---------- Schermata 3: foto ----------
$("scatta").addEventListener("click", async () => {
  const video = $("video");
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;                   // dimensioni reali del video, non quelle a schermo
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);    // il file salvato NON e' a specchio
  const blob = await new Promise((ok) => canvas.toBlob(ok, "image/jpeg", 0.92));

  const fd = new FormData();
  fd.append("subject_id", soggetto);
  fd.append("session", sessione);
  fd.append("file", blob, "foto.jpg");               // il nome "file" deve coincidere con api.py

  $("scatta").disabled = true;
  $("stato-foto").textContent = "Salvo la foto...";  // controllo del volto disattivato in api.py: e' immediato
  try {
    const r = await fetch("/api/photo", { method: "POST", body: fd });
    if (!r.ok) throw new Error(await messaggioErrore(r));
  } catch (err) {
    // Es. nessun volto o due persone: il server non l'ha salvata, si rifa' lo scatto.
    $("stato-foto").textContent = "Foto non salvata. " + err.message + " Riprova.";
    $("scatta").disabled = false;
    return;
  }
  nFoto++;
  $("stato-foto").textContent = "";
  $("scatta").disabled = false;
  if (nFoto < N_FOTO) {
    $("istruzione-foto").textContent = ISTRUZIONI[nFoto];
    $("conta-foto").textContent = `Foto ${nFoto + 1} di ${N_FOTO}`;
  } else {
    stream.getTracks().forEach((t) => t.stop());     // spegne la webcam
    iniziaTasti();
  }
});

// ---------- Schermata 4: keystroke ----------
function iniziaTasti() {
  $("frase").textContent = FRASE;
  $("intro-tasti").textContent =
    `Scrivi la frase e premi Invio. Le prime ${N_PROVA} volte sono di prova, poi ne servono ${N_VALIDE}. ` +
    "Se sbagli, finisci e riscrivila: non usare Backspace, Shift o le frecce.";
  aggiornaStato("");
  mostra("tasti");
  $("campo").focus();
}

function aggiornaStato(extra) {
  const conta = nProve < N_PROVA
    ? `Prova ${nProve + 1} di ${N_PROVA}`
    : `Ripetizione valida ${nValide + 1} di ${N_VALIDE}`;
  $("stato-tasti").textContent = conta + (extra ? " - " + extra : "");
}

function azzera() {
  eventi = [];
  iniziato = false;
  premuti.clear();
  usatoBackspace = false;
  testoScritto = "";
  $("campo").value = "";
}

function sequenzaGiusta(evs) {
  // Stessa regola di keystrokes() + extract_features() in Python: si accoppiano pressione
  // e rilascio dello stesso tasto fisico, si ordinano per pressione e i caratteri devono
  // essere esattamente la frase + Invio. Shift, frecce o tasti in piu' la rendono non valida.
  const aperti = new Map();
  const fatti = [];
  for (const e of [...evs].sort((a, b) => a.t - b.t)) {
    if (e.type === "down") {
      if (!aperti.has(e.code)) aperti.set(e.code, e);
    } else if (aperti.has(e.code)) {
      fatti.push(aperti.get(e.code));
      aperti.delete(e.code);
    }
  }
  if (aperti.size > 0) return false;                 // tasto premuto e mai rilasciato
  fatti.sort((a, b) => a.t - b.t);
  const attesi = [...FRASE, "Enter"];
  return fatti.length === attesi.length && fatti.every((e, i) => e.key === attesi[i]);
}

const campo = $("campo");

campo.addEventListener("keydown", (e) => {
  if (e.repeat) return;                              // ripetizione automatica del sistema: non e' una pressione vera
  if (!iniziato) {
    if (e.key.length !== 1) return;                  // Tab, Shift, Invio... prima di scrivere: ignorati
    iniziato = true;
  }
  premuti.add(e.code);
  if (e.key === "Backspace") usatoBackspace = true;
  if (e.key === "Enter") testoScritto = campo.value; // fotografa il testo prima dell'invio
  eventi.push({ type: "down", key: e.key, code: e.code, t: e.timeStamp }); // t grezzo, senza arrotondare
});

campo.addEventListener("keyup", (e) => {
  if (!premuti.has(e.code)) return;                  // keyup di un tasto premuto prima di iniziare: ignorato
  premuti.delete(e.code);
  eventi.push({ type: "up", key: e.key, code: e.code, t: e.timeStamp });
  if (e.key === "Enter") fineRipetizione();          // l'Invio rilasciato chiude la ripetizione
});

campo.addEventListener("paste", (e) => e.preventDefault());
campo.addEventListener("drop", (e) => e.preventDefault());

async function fineRipetizione() {
  const valida = testoScritto === FRASE && !usatoBackspace && sequenzaGiusta(eventi);
  const rep = {
    subject_id: soggetto,
    session: sessione,
    phrase: FRASE,
    typed_text: testoScritto,
    valid: valida,
    browser: nomeBrowser(),
    events: eventi,
  };
  azzera();

  if (nProve < N_PROVA) {                            // ripetizioni di prova: non si salvano
    nProve++;
    const nota = valida ? "" : "questa prova aveva un errore. ";
    aggiornaStato(nota + (nProve < N_PROVA ? "" : "da qui si salva."));
    return;
  }

  // Mentre si salva il campo e' bloccato: senza, un Invio premuto durante il salvataggio
  // mescolerebbe due ripetizioni negli stessi eventi.
  campo.disabled = true;
  aggiornaStato("salvataggio...");
  let esito = null;
  try {
    const r = await fetch("/api/keystroke", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(rep),
    });
    if (!r.ok) throw new Error(await messaggioErrore(r));
    esito = await r.json();
  } catch (err) {
    aggiornaStato("non salvata (" + err.message + "), riscrivi la frase.");
  }
  campo.disabled = false;
  azzera();                                          // scarta quello che e' arrivato nel frattempo
  if (esito === null) { campo.focus(); return; }

  // Conta il giudizio del server: e' lo stesso controllo che fara' l'analisi.
  if (esito.valid) {
    nValide++;
    if (nValide >= N_VALIDE) { mostra("fine"); return; }
    aggiornaStato("");
  } else {
    aggiornaStato("errore di battitura o tasto in piu': riscrivi la frase.");
  }
  campo.focus();                                     // un campo disabilitato perde il focus
}