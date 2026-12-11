"use strict"; // modalita' rigorosa: JavaScript segnala piu' errori invece di ignorarli

// ---------- Costanti del protocollo (formato_keystroke.md) ----------
const FRASE = "ogni persona scrive a modo suo"; // deve essere identica a PHRASE in api.py
const N_FOTO = 5;       // foto per sessione (la guida dice 5-8)
const N_PROVA = 2;      // ripetizioni di prova: NON vengono salvate
const N_VALIDE = 10;    // ripetizioni valide da salvare
const ISTRUZIONI = [    // una posa per foto, cosi' c'e' un po' di variabilita'
  "Guarda dritto verso la webcam.",
  "Guarda dritto, con un leggero sorriso.",
  "Ruota la testa un poco a sinistra.",
  "Ruota la testa un poco a destra.",
  "Guarda dritto, espressione neutra.",
];

// ---------- Stato dell'app (variabili che cambiano mentre si usa) ----------
let soggetto = "";      // codice del soggetto, es. "s07"
let sessione = 1;       // 1 oppure 2
let stream = null;      // il flusso video della webcam
let nFoto = 0;          // foto gia' salvate

let eventi = [];        // eventi keydown/keyup della ripetizione in corso
let iniziato = false;   // true dopo il primo carattere vero
let premuti = new Set();// tasti attualmente premuti (per abbinare ogni keyup al suo keydown)
let usatoBackspace = false; // true se in questa ripetizione e' stato premuto Backspace
let testoScritto = "";  // testo nel campo nel momento in cui si preme Invio
let nProve = 0;         // ripetizioni di prova fatte
let nValide = 0;        // ripetizioni valide salvate
let invioInCorso = false; // evita di inviare due volte la stessa ripetizione

// ---------- Scorciatoie ----------
const $ = (id) => document.getElementById(id); // $("campo") al posto di document.getElementById("campo")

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
  return ua; // se non lo riconosce, salva il testo intero
}

// ---------- Schermata 1: consenso ----------
$("accetto").addEventListener("change", () => {
  $("vai-consenso").disabled = !$("accetto").checked; // il bottone si attiva solo con la spunta
});
$("vai-consenso").addEventListener("click", () => mostra("dati"));

// ---------- Schermata 2: dati del soggetto ----------
$("vai-dati").addEventListener("click", async () => {
  soggetto = $("soggetto").value.trim();            // trim: toglie gli spazi ai bordi
  sessione = Number($("sessione").value);           // il valore del select e' testo: lo faccio numero
  // Chiede al server se il codice va bene su QUESTO pc (formato s07 e blocco della postazione),
  // PRIMA di accendere la webcam: un codice sbagliato si scopre subito.
  try {
    const r = await fetch("/api/subject/" + encodeURIComponent(soggetto));
    if (!r.ok) {
      const err = await r.json();                     // FastAPI mette il motivo in "detail"
      $("err-dati").textContent = "Codice non valido: " +
        (typeof err.detail === "string" ? err.detail : "controlla il codice.");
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
      audio: false,                                  // il microfono non serve
    });
  } catch (err) {
    $("err-dati").textContent = "Webcam non disponibile: " + err.message;
    return;
  }
  $("video").srcObject = stream;                     // collega il flusso al tag <video>
  $("istruzione-foto").textContent = ISTRUZIONI[0];
  $("conta-foto").textContent = `Foto 1 di ${N_FOTO}`;
  mostra("foto");
});

// ---------- Schermata 3: foto ----------
$("scatta").addEventListener("click", async () => {
  const video = $("video");
  const canvas = document.createElement("canvas");   // tela invisibile su cui copiare il fotogramma
  canvas.width = video.videoWidth;                   // dimensioni reali del video, non quelle a schermo
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);    // copia il fotogramma attuale sulla tela
  // toBlob e' a callback: lo trasformo in Promise per poter usare await.
  const blob = await new Promise((ok) => canvas.toBlob(ok, "image/jpeg", 0.92));

  const fd = new FormData();                         // formato "form" con file allegato
  fd.append("subject_id", soggetto);
  fd.append("session", sessione);
  fd.append("file", blob, "foto.jpg");               // il nome "file" deve coincidere con api.py

  $("scatta").disabled = true;                       // evita doppi clic mentre invia
  try {
    const r = await fetch("/api/photo", { method: "POST", body: fd });
    if (!r.ok) throw new Error("errore del server " + r.status);
  } catch (err) {
    $("stato-foto").textContent = "Foto non salvata: " + err.message + ". Riprova.";
    $("scatta").disabled = false;
    return;                                          // non conta la foto e non va avanti
  }
  nFoto++;
  $("stato-foto").textContent = "";
  $("scatta").disabled = false;
  if (nFoto < N_FOTO) {
    $("istruzione-foto").textContent = ISTRUZIONI[nFoto];
    $("conta-foto").textContent = `Foto ${nFoto + 1} di ${N_FOTO}`;
  } else {
    stream.getTracks().forEach((t) => t.stop());     // spegne la webcam (si spegne la lucina)
    iniziaTasti();
  }
});

// ---------- Schermata 4: keystroke ----------
function iniziaTasti() {
  $("frase").textContent = FRASE;
  $("intro-tasti").textContent =
    `Scrivi la frase e premi Invio. Le prime ${N_PROVA} volte sono di prova, poi ne servono ${N_VALIDE}. ` +
    "Se sbagli, riscrivila: non usare Backspace.";
  aggiornaStato("");
  mostra("tasti");
  $("campo").focus();                                // cursore gia' nel campo
}

function aggiornaStato(extra) {
  // Scrive il contatore e un eventuale messaggio sotto il campo.
  const conta = nProve < N_PROVA
    ? `Prova ${nProve + 1} di ${N_PROVA}`
    : `Ripetizione valida ${nValide + 1} di ${N_VALIDE}`;
  $("stato-tasti").textContent = conta + (extra ? " - " + extra : "");
}

function azzera() {
  // Prepara il campo per una nuova ripetizione.
  eventi = [];
  iniziato = false;
  premuti.clear();
  usatoBackspace = false;
  testoScritto = "";
  $("campo").value = "";
}

const campo = $("campo");

campo.addEventListener("keydown", (e) => {
  if (e.repeat) return;                              // ripetizione automatica del sistema: NON e' una pressione vera
  if (!iniziato) {
    if (e.key.length !== 1) return;                  // Tab, Shift, Invio... prima di scrivere: ignorati
    iniziato = true;                                 // primo carattere vero: da qui si registra
  }
  premuti.add(e.code);                               // segna il tasto come premuto
  if (e.key === "Backspace") usatoBackspace = true;  // la ripetizione non sara' valida
  if (e.key === "Enter") testoScritto = campo.value; // fotografa il testo prima dell'invio
  eventi.push({ type: "down", key: e.key, code: e.code, t: e.timeStamp }); // t GREZZO, senza arrotondare
});

campo.addEventListener("keyup", (e) => {
  if (!premuti.has(e.code)) return;                  // keyup di un tasto premuto prima di iniziare: ignorato
  premuti.delete(e.code);
  eventi.push({ type: "up", key: e.key, code: e.code, t: e.timeStamp });
  if (e.key === "Enter") fineRipetizione();          // l'Invio rilasciato chiude la ripetizione
});

// Incolla e trascina disabilitati: devono contare solo i tasti veri.
campo.addEventListener("paste", (e) => e.preventDefault());
campo.addEventListener("drop", (e) => e.preventDefault());

async function fineRipetizione() {
  if (invioInCorso) return;
  invioInCorso = true;
  // Valida = testo esattamente uguale alla frase E nessun Backspace (formato_keystroke.md, sezione 4).
  const valida = testoScritto === FRASE && !usatoBackspace;
  const rep = {
    subject_id: soggetto,
    session: sessione,
    phrase: FRASE,
    typed_text: testoScritto,
    valid: valida,
    browser: nomeBrowser(),
    events: eventi,
  };
  azzera(); // subito, cosi' l'utente puo' ricominciare

  if (nProve < N_PROVA) {                            // ripetizioni di prova: non si salvano
    nProve++;
    aggiornaStato(nProve < N_PROVA ? "" : "da qui si salva.");
    invioInCorso = false;
    return;
  }
  try {
    const r = await fetch("/api/keystroke", {
      method: "POST",
      headers: { "Content-Type": "application/json" }, // dice al server che il corpo e' JSON
      body: JSON.stringify(rep),                       // oggetto JavaScript -> testo JSON
    });
    if (!r.ok) throw new Error("errore del server " + r.status);
  } catch (err) {
    aggiornaStato("non salvata (" + err.message + "), riscrivi la frase.");
    invioInCorso = false;
    return;
  }
  // Salvata anche se sbagliata (valid:false), ma conta solo se valida.
  if (valida) {
    nValide++;
    if (nValide >= N_VALIDE) { mostra("fine"); invioInCorso = false; return; }
    aggiornaStato("");
  } else {
    aggiornaStato("errore o Backspace: riscrivi la frase.");
  }
  invioInCorso = false;
}
